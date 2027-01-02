# SPDX-License-Identifier: Apache-2.0
"""Time all eight PP global RPA groups on one TPU7x core, including KV writes.

Compare the serving default with a rolled KV-head loop. Keep fused streams and
exponential offload disabled. Use --bkv 1024 to isolate the loop. Small cases
also check both paths against the existing FP32 reference. For a failed small
case use --audit-writes --cases ragged_multi_req to inspect the page writes.
Use --audit-reuse to continue or recycle those pages. Use --native for a
block-size sweep with the serving loop flag unchanged. To compare two
requests in a specified compile bucket, repeat --shared with each pair of
prefix and query lengths, e.g. --shared 65536+1024,8192+256,2048.
"""

import argparse
import dataclasses
import functools
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import test_muse_pp_rpa_streams_verify as verify
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.attention.pallas.batched_rpa import kernel, schedule
from sglang_tpu.megakernels.muse_megakernel.prefill.pp import rpa
from sglang_tpu.megakernels.muse_megakernel.prefill.sptp import rpa as sprpa

CASES = {
    name: verify.DEFAULT_CASES[name]
    for name in (
        "short_ctx0_t1024",
        "unaligned_ctx1333_t1024",
        "ragged_multi_req",
        "partial_q_skip_pad_q",
    )
}
for ctx, live, padded in (
    (131072, 300, 1024),
    (131072, 1024, 1024),
    (524288, 1024, 1024),
    (131072, 4096, 4096),
    (131072, 8192, 8192),
):
    name = f"ctx{ctx}_q{live}"
    CASES[name] = verify.VerifyCase(
        name, (ctx,), (live,), padded, check_f32_ref=False, bench=True
    )


DEFAULT_CASES = tuple(CASES)
for ctx in (8192, 131072, 524288):
    for live in (2048, 3072):
        name = f"ctx{ctx}_q{live}"
        CASES[name] = verify.VerifyCase(
            name, (ctx,), (live,), live, check_f32_ref=False, bench=True
        )


# Optional chunk-sharing probes. Each pair of passes advances the same
# continuing request by 2048 tokens and finishes one waiting request.
# Run with --native --bkv 1024 to keep the serving kernel unchanged.
for name, ctxs, queries in (
    ("share_continuation", (655360,), (2048,)),
    ("share_long_waiter", (717568,), (2167,)),
    ("share_short_waiter", (65536,), (256,)),
    ("share_long_first", (655360, 717568), (1024, 2167)),
    ("share_short_first", (655360, 65536), (1024, 256)),
    ("share_short_only", (655360, 65536), (1792, 256)),
    ("share_tail_1024", (656384,), (1024,)),
    ("share_tail_256", (657152,), (256,)),
):
    padded = ((sum(queries) + 1023) // 1024) * 1024
    CASES[name] = verify.VerifyCase(
        name, ctxs, queries, padded, check_f32_ref=False, bench=True
    )


@functools.partial(jax.jit, donate_argnums=(0,), static_argnames=("bkv", "rolled"))
def layer(pool, qs, new_kv, lengths, pages, cu_q, dist, *, bkv, rolled):
    # The serving wrapper couples the KV loop to streams. Set the loop alone
    # before building the shared schedule, then retain every group's output.
    cfg = rpa.pp_rpa_configs(
        num_q_heads=verify.GROUP_Q_HEADS,
        num_kv_heads=verify.KV_GROUP,
        head_dim=verify.HEAD_DIM,
        total_q_tokens=qs[0].shape[1],
        num_seqs=lengths.shape[0],
        num_page_indices=pages.size,
        dtype_q=qs[0].dtype,
        dtype_kv=pool.dtype,
        page_size=verify.PAGE_SIZE,
        sm_scale=verify.SM_SCALE,
        sliding_window=None,
        blocks=(rpa.GLOBAL_BQ, bkv),
        vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes,
        skip_zero_roll_stitch=True,
        out_head_norm_eps=verify.RMS_EPS,
        streams_fused=False,
    )
    cfg = dataclasses.replace(
        cfg, serve=dataclasses.replace(cfg.serve, transposed_kv_loop=rolled)
    )
    sched = schedule.generate_rpa_metadata(
        cu_q,
        lengths,
        sprpa.extend_distribution(dist),
        cfgs=cfg,
        skip_kv_update=False,
        cp_rank=None,
        kv_lens_global=None,
    )
    outputs = []
    for g in range(verify.N_KV_GROUPS):
        out, pool, _ = kernel.rpa_kernel(
            cu_q,
            lengths,
            pages,
            sched,
            qs[g],
            new_kv[g],
            pool,
            None,
            cfgs=cfg,
            lse_hbm=None,
            cp_rank=None,
            kv_lens_global=None,
            kv_cache_row0=jnp.array([g * 2 * verify.KV_GROUP], dtype=jnp.int32),
        )
        outputs.append(out)
    return pool, outputs


def compare(case, refs, control, candidate):
    def kv_bytes(pool):
        return np.asarray(jax.lax.bitcast_convert_type(pool, jnp.uint8))

    kv_exact = np.array_equal(kv_bytes(control[0]), kv_bytes(candidate[0]))
    n = sum(case.q_lens)
    exact = True
    max_abs = 0.0
    min_cos = 1.0
    f32_cos = [1.0, 1.0] if case.check_f32_ref else None
    for g in range(verify.N_KV_GROUPS):
        a, b = [
            verify._unpack_o_tok(result[1][g], case.total_q_tokens)[:n]
            for result in (control, candidate)
        ]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"Nonfinite output in {case.name}, group {g}")
        exact &= np.array_equal(a.view(np.uint32), b.view(np.uint32))
        error, _, cosine = verify._metrics(b, a)
        max_abs = max(max_abs, error)
        min_cos = min(min_cos, cosine)
        if f32_cos is not None:
            target = verify._f32_reference_group(case, refs, g)[:n]
            if not np.isfinite(target).all():
                raise ValueError(f"Nonfinite reference in {case.name}, group {g}")
            for i, value in enumerate((a, b)):
                f32_cos[i] = min(f32_cos[i], verify._metrics(value, target)[2])

    # Match the absolute and cosine thresholds of the streams verifier.
    passed = kv_exact and max_abs < 0.05 and min_cos > 0.9995
    if f32_cos is not None:
        passed &= min(f32_cos) > 0.995
    return {
        "case": case.name,
        "kv_exact": kv_exact,
        "output_exact": exact,
        "max_abs": max_abs,
        "min_cos": min_cos,
        "f32_cos": f32_cos,
        "passed": passed,
    }


def expected_writes(case, pages, before, new_kv):
    """Check bytes by logical region, independent of the kernel write schedule.

    The fixture gives every sequence its own permuted page IDs. Keep padding
    separate from live tokens, including page zero and stray unmapped pages.
    """
    page_size = before.shape[-1]
    table = pages.reshape(len(case.ctxs), -1)
    if (
        np.unique(table).size != table.size
        or table.min() < 1
        or table.max() >= len(before)
    ):
        raise ValueError("expected disjoint one-based page IDs")
    if new_kv.shape[:-1] != before.shape[1:-1] or new_kv.shape[-1] < sum(case.q_lens):
        raise ValueError("incomplete KV operand")

    regions = np.zeros((len(before), page_size), dtype=np.int8)
    expected = before.copy()
    offset = 0
    for ids, ctx, count in zip(table, case.ctxs, case.q_lens, strict=True):
        for pos in range(ctx + count):
            page = ids[pos // page_size]
            lane = pos % page_size
            if pos < ctx:
                regions[page, lane] = 1
            else:
                regions[page, lane] = 2
                expected[page, ..., lane] = new_kv[..., offset + pos - ctx]
        offset += count

    return regions, expected


def write_errors(case, pages, before, new_kv, actual, reference):
    if before.shape != actual.shape or before.shape != reference.shape:
        raise ValueError("incompatible pools")
    regions, expected = expected_writes(case, pages, before, new_kv)
    page_size = before.shape[-1]

    def errors(other):
        diff = (actual != other).reshape(len(before), -1, page_size)
        by_lane = np.count_nonzero(diff, axis=1)
        return {
            name: int(by_lane[regions == index].sum())
            for index, name in enumerate(("unused", "prefix", "append"))
        }

    return {"vs_expected": errors(expected), "vs_default": errors(reference)}


def audit_writes(case, bkv):
    """Cross the KV block size and loop flag on small fixtures without timing."""
    qs, kv, pool, lengths, pages, cu_q, dist, _ = verify._build_pool_and_inputs(
        case, num_kv_groups=verify.N_KV_GROUPS
    )
    before = np.asarray(pool).view(np.uint8)
    operands = np.concatenate([np.asarray(group).view(np.uint8) for group in kv])
    reference = None
    passed = True
    for size in dict.fromkeys((rpa.DEFAULT_GLOBAL_BKV, bkv)):
        for rolled in (False, True):
            result, out = layer(
                pool.copy(), qs, kv, lengths, pages, cu_q, dist, bkv=size, rolled=rolled
            )
            jax.block_until_ready((result, out))
            actual = np.asarray(result).view(np.uint8)
            if reference is None:
                reference = actual
            counts = write_errors(
                case, np.asarray(pages), before, operands, actual, reference
            )
            ok = not any(counts["vs_default"].values()) and not any(
                counts["vs_expected"][key] for key in ("prefix", "append")
            )
            print(
                json.dumps(
                    {
                        "audit": case.name,
                        "bkv": size,
                        "rolled": rolled,
                        "mismatched_bytes": counts,
                        "passed": ok,
                    }
                ),
                flush=True,
            )
            passed &= ok
    return passed


def tail_pages(case, pages):
    """Physical pages ending in unused lanes after each non-aligned sequence."""
    length = np.add(case.ctxs, case.q_lens)
    if np.any(length % verify.PAGE_SIZE == 0):
        raise ValueError("expected a partial last page for every request")
    table = pages.reshape(len(length), -1)
    return table[np.arange(len(length)), length // verify.PAGE_SIZE]


def locate_slack(case, pages, actual, ref):
    """Count differences outside the live prefix and append, grouped by owner."""
    last = tail_pages(case, pages)
    changed = (actual != ref).reshape(len(actual), -1, verify.PAGE_SIZE)
    by_page = changed.sum(axis=(1, 2))
    offsets = np.add(case.ctxs, case.q_lens) % verify.PAGE_SIZE
    tail = [
        int(changed[p, :, off:].sum()) for p, off in zip(last, offsets, strict=True)
    ]
    by_page[last] -= np.asarray(tail, dtype=by_page.dtype)
    # Live differences on any page also trip this guard.
    return {"tail": tail, "page_zero": int(by_page[0]), "other": int(by_page[1:].sum())}


def recycle(pages, last):
    """Give each request the previous request's former tail as its first page."""
    table = pages.reshape(len(last), -1).copy()
    if not np.all((table == last[:, None]).sum(axis=1) == 1):
        raise ValueError("missing or duplicate tail")
    cols = (table == last[:, None]).argmax(axis=1)
    table[np.arange(len(last)), cols] = table[:, 0].copy()
    table[:, 0] = np.roll(last, 1)
    return table.reshape(-1)


def follow_inputs(first, refs, pages, *, reuse):
    """Either append to the original requests or give their pages to new ones."""
    page_size = verify.PAGE_SIZE
    n = len(first.ctxs)
    if reuse:
        ctx = (0,) * n
        q = tuple(page_size * count for count in (1, 2, 3, 2))
        pages = recycle(pages, tail_pages(first, pages))
    else:
        ctx = tuple(c + q for c, q in zip(first.ctxs, first.q_lens, strict=True))
        # Fill the last partial page and cross into one more page where possible.
        limit = pages.size // n * page_size
        q = tuple(min(limit - c, (-c) % page_size + page_size) for c in ctx)
    case = verify.VerifyCase(
        "recycle" if reuse else "append", ctx, q, first.total_q_tokens
    )
    qs, kv, _, lens, _, cu, dist, target = verify._build_pool_and_inputs(
        case, num_kv_groups=verify.N_KV_GROUPS, seed=5678 if reuse else 9012
    )
    if not reuse:
        # Replace random cached K/V in the FP32 reference by the first step's
        # actual history. The append uses its own new queries and keys/values.
        for s, (lo, hi) in enumerate(zip(refs[-1][:-1], refs[-1][1:], strict=True)):
            for h in range(verify.KV_HEADS):
                for i in (1, 2):
                    target[i + 2][s][h] = np.concatenate(
                        (refs[i + 2][s][h], refs[i][lo:hi, h])
                    )
    return case, (qs, kv, lens, jnp.asarray(pages), cu, dist), target


def audit_reuse(bkv):
    """Trace the ragged fixture, then branch from the same first-step KV pool."""
    first = CASES["ragged_multi_req"]
    qs, kv, pool, lens, pages, cu, dist, refs = verify._build_pool_and_inputs(
        first, num_kv_groups=verify.N_KV_GROUPS
    )
    args = qs, kv, lens, pages, cu, dist
    table = np.asarray(pages)
    before = np.asarray(pool).view(np.uint8)
    new = np.concatenate([np.asarray(group).view(np.uint8) for group in kv])
    _, expected = expected_writes(first, table, before, new)
    clean = jnp.asarray(expected.view(pool.dtype))
    steps = [
        functools.partial(layer, bkv=size, rolled=False)
        for size in (rpa.DEFAULT_GLOBAL_BKV, bkv)
    ]
    results = [jax.block_until_ready(step(pool.copy(), *args)) for step in steps]
    control = np.asarray(results[0][0]).view(np.uint8)
    report = compare(first, refs, *results)
    report["bkv"] = bkv
    report["vs_input"] = [
        locate_slack(first, table, np.asarray(x[0]).view(np.uint8), expected)
        for x in results
    ]
    report["vs_default"] = locate_slack(
        first, table, np.asarray(results[1][0]).view(np.uint8), control
    )
    # Preserve the original strict full-pool verdict even if reuse later passes.
    passed = report["passed"] and all(
        not x["other"] and not x["page_zero"] for x in report["vs_input"]
    )
    report["passed"] = passed
    print(json.dumps(report, allow_nan=False), flush=True)
    for reuse in (False, True):
        case, new_args, target = follow_inputs(first, refs, table, reuse=reuse)
        used, checks = [], []
        for step, (old_pool, _) in zip(steps, results, strict=True):
            dirty = jax.block_until_ready(step(old_pool.copy(), *new_args))
            fresh = jax.block_until_ready(step(clean.copy(), *new_args))
            pair = compare(
                dataclasses.replace(case, check_f32_ref=False), None, dirty, fresh
            )
            checks.append(pair["output_exact"] and pair["kv_exact"])
            used.append(dirty)
        report = compare(case, target, *used)
        # Check expected KV independently too, in case both paths wrote the
        # same wrong bytes. Every new sequence ends at a page boundary.
        inputs = np.concatenate([np.asarray(x).view(np.uint8) for x in new_args[1]])
        _, want = expected_writes(case, np.asarray(new_args[3]), expected, inputs)
        report.update(
            bkv=bkv,
            q_lens=case.q_lens,
            clean_exact=checks,
            expected_exact=[
                np.array_equal(np.asarray(x[0]).view(np.uint8), want) for x in used
            ],
        )
        report["passed"] &= all(checks) and all(report["expected_exact"])
        passed &= report["passed"]
        print(json.dumps(report, allow_nan=False), flush=True)
    return passed


def run(case, bkv, rounds, iters, *, native=False):
    qs, kv, pool, lengths, pages, cu_q, dist, refs = verify._build_pool_and_inputs(
        case, num_kv_groups=verify.N_KV_GROUPS
    )
    args = (qs, kv, lengths, pages, cu_q, dist)
    steps = (
        functools.partial(layer, bkv=rpa.DEFAULT_GLOBAL_BKV, rolled=False),
        functools.partial(layer, bkv=bkv, rolled=not native),
    )
    results = [jax.block_until_ready(step(pool.copy(), *args)) for step in steps]
    row = compare(case, refs, *results)
    if case.bench:
        # Separate donated buffers. Compare fresh outputs above and warm up
        # both paths before alternating the order of the timed calls.
        pools = [x[0] for x in results]
        samples = [[], []]
        for r in range(rounds + 1):
            for i in (r % 2, 1 - r % 2):
                start = time.perf_counter()
                for _ in range(iters):
                    pools[i], out = steps[i](pools[i], *args)
                jax.block_until_ready((pools[i], out))
                if r:
                    samples[i].append(1000 * (time.perf_counter() - start) / iters)
        row.update(baseline_ms=samples[0], rolled_ms=samples[1])
    if native:
        row["native_bkv"] = bkv
        if case.bench:
            row["native_ms"] = row.pop("rolled_ms")
    print(json.dumps(row, allow_nan=False), flush=True)
    return row["passed"]


def shared_case(spec: str) -> verify.VerifyCase:
    """Parse two prefix+query lengths and the padded token bucket."""
    try:
        first, second, pad = spec.split(",")
        ctx0, q0 = map(int, first.split("+"))
        ctx1, q1 = map(int, second.split("+"))
        padded = int(pad)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Use PREFIX+QUERY,PREFIX+QUERY,PADDED for --shared"
        ) from exc
    if min(ctx0, ctx1) < 0 or min(q0, q1) <= 0 or max(ctx0 + q0, ctx1 + q1) > 2**20:
        raise argparse.ArgumentTypeError(
            "Each request needs a live query within a 1M context"
        )
    if padded % 1024 or not q0 + q1 <= padded <= 8192:
        raise argparse.ArgumentTypeError(
            "Choose a 1024-token bucket that covers both queries, up to 8192"
        )
    return verify.VerifyCase(
        f"shared_{ctx0}_{q0}_{ctx1}_{q1}_{padded}",
        (ctx0, ctx1),
        (q0, q1),
        padded,
        check_f32_ref=False,
        bench=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bkv", type=int, choices=rpa.VALID_GLOBAL_BKV, default=1536)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--cases", nargs="+", choices=CASES, default=DEFAULT_CASES)
    selection.add_argument(
        "--shared",
        action="append",
        type=shared_case,
        metavar="PREFIX+QUERY,PREFIX+QUERY,PADDED",
        help="Time a pair of sequences in a fixed bucket. Repeat for additional pairs.",
    )
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=6)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--native",
        action="store_true",
        help="Keep the serving loop setting on both paths.",
    )
    mode.add_argument(
        "--audit-reuse",
        action="store_true",
        help="Check the ragged fixture and its next requests.",
    )
    mode.add_argument(
        "--audit-writes",
        action="store_true",
        help="Check small-case KV writes against the input bytes for both loop settings. Skip timings.",
    )
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2 or args.iters < 1:
        parser.error("Use a positive even round count and at least one iteration")
    if args.shared and (args.audit_writes or args.audit_reuse):
        parser.error("--shared is for timings only")
    if jax.default_backend() != "tpu":
        parser.error("Run on TPU")
    if args.audit_reuse:
        if args.cases != DEFAULT_CASES:
            parser.error("--audit-reuse uses a fixed sequence of cases")
        return 0 if audit_reuse(args.bkv) else 1
    if args.audit_writes:
        if any(not CASES[name].check_f32_ref for name in args.cases):
            parser.error("--audit-writes requires explicit small cases")
        passed = True
        for name in args.cases:
            passed &= audit_writes(CASES[name], args.bkv)
        return 0 if passed else 1
    print(
        f"baseline={rpa.DEFAULT_GLOBAL_BKV} {'native' if args.native else 'rolled'}={args.bkv} "
        f"groups={verify.N_KV_GROUPS} rounds={args.rounds} iters={args.iters}",
        flush=True,
    )
    passed = True
    for case in args.shared or [CASES[name] for name in args.cases]:
        passed &= run(case, args.bkv, args.rounds, args.iters, native=args.native)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
