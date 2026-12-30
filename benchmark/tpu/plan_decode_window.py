"""Compare hybrid TPU decode pool ratios under an observed KV byte budget.

Use per-rank capacities after alignment. Include every layer sharing each
pool's lifetime, including draft layers. This is a planning tool for the
ratio-sized, separate FULL and SWA pools. It does not change a running server.
"""

import argparse
import json
from fractions import Fraction


def plan(
    *,
    full_tokens: int,
    window_tokens: int,
    full_bytes: int,
    window_bytes: int,
    page_size: int,
    min_window_tokens: int,
    ratios: list[Fraction],
) -> dict:
    """Return page-aligned estimates and a decode overlay, or no proposal."""
    if (
        min(
            full_tokens,
            window_tokens,
            full_bytes,
            window_bytes,
            page_size,
            min_window_tokens,
        )
        <= 0
    ):
        raise ValueError(
            "pool sizes, bytes per token and window floor must be positive"
        )
    # Match KVCacheConfigurator's TPU window alignment. A sub-page
    # remainder on the FULL side cannot be assigned to a new sequence.
    window_alignment = 8 * page_size
    if full_tokens % page_size or window_tokens % window_alignment:
        raise ValueError(
            "use the observed page-aligned FULL and eight-page-aligned SWA capacities"
        )
    if not ratios or any(not 0 < ratio <= 1 for ratio in ratios):
        raise ValueError("supply at least one ratio in (0, 1]")

    # Only credit allocated rows. Rounding slack in the original budget
    # and any memory outside these two pools is unavailable to the model.
    budget = full_tokens * full_bytes + window_tokens * window_bytes
    estimates = []
    for ratio in sorted(set(ratios), reverse=True):
        # The runtime consumes a floating point server argument.
        value = float(ratio)
        if value == 0:
            raise ValueError("ratio is too small for a server argument")
        cost = full_bytes + Fraction(value) * window_bytes
        full = budget // (page_size * cost) * page_size
        window = int(full * value) // window_alignment * window_alignment
        eligible = (
            full > full_tokens
            and min_window_tokens <= window < window_tokens
            and full * full_bytes + window * window_bytes <= budget
        )
        estimates.append(
            dict(ratio=value, full_tokens=full, window_tokens=window, eligible=eligible)
        )

    best = max(
        (row for row in estimates if row["eligible"]),
        key=lambda row: (row["full_tokens"], row["window_tokens"]),
        default=None,
    )
    return {
        "budget_bytes": budget,
        "min_window_tokens": min_window_tokens,
        "estimates": estimates,
        "decode_overlay": {"swa_full_tokens_ratio": best["ratio"]} if best else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-tokens", type=int, required=True)
    parser.add_argument("--window-tokens", type=int, required=True)
    parser.add_argument(
        "--full-bytes", type=int, required=True, help="bytes per FULL token"
    )
    parser.add_argument(
        "--window-bytes", type=int, required=True, help="bytes per SWA token"
    )
    parser.add_argument("--page-size", type=int, required=True)
    parser.add_argument(
        "--min-window-tokens",
        type=int,
        required=True,
        help="window budget to retain, including admission headroom",
    )
    parser.add_argument(
        "ratios", type=Fraction, nargs="+", help="ratios to evaluate, such as 1/32"
    )
    try:
        result = plan(**vars(parser.parse_args(argv)))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
