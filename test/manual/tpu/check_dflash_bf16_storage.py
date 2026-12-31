# SPDX-License-Identifier: Apache-2.0
"""CPU-only layout check for two BF16 draft linear paths.

Use an SGLang CPU unit environment. Synthetic TP8 shapes only. Input to the
FC layer is configurable. Count unique storages after registration, compare
each path with its own old output, and re-run the fallback under export.
"""

import argparse
import json

import torch
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from torch import nn
from torch.nn.functional import linear

from sglang_tpu.kmajor_bf16_linear import (
    install_kmajor_bf16_linears,
    kernel_weight,
    share_frozen_kmajor_weights,
)

NAMES = ("kernel_projection", "o_proj", "gate_up_proj", "down_proj")
DIMS = (
    ("kernel_projection", 8192, 2048),
    ("kernel_projection", 8192, 2048),
    ("qkv_proj", 8192, 1280),
    ("o_proj", 1024, 8192),
    ("gate_up_proj", 8192, 7168),
    ("down_proj", 3584, 8192),
)


def layer(k, n):
    m = LinearBase.__new__(LinearBase)
    nn.Module.__init__(m)
    m.quant_method = UnquantizedLinearMethod()
    m.weight = nn.Parameter(
        torch.randn(n, k, dtype=torch.bfloat16), requires_grad=False
    )
    return m


def footprint(m):
    ts = (*m.parameters(), *m.buffers())
    d = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in ts}
    return len(d), sum(d.values())


class Pair(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.proj = layer

    def forward(self, x):
        return self.proj.quant_method.apply(self.proj, x), x @ kernel_weight(self.proj)


@torch.no_grad()
def run(width, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    dims = DIMS * 5 + (("fc", width, 8192),)
    model = nn.ModuleList([nn.ModuleDict({name: layer(k, n)}) for name, k, n in dims])
    native = footprint(model)
    assert install_kmajor_bf16_linears(model) == len(dims)
    before = footprint(model)
    buckets = (1, 8, 16, 24, 32)
    xs = {
        k: torch.randn(max(buckets), k, dtype=torch.bfloat16)
        for k in sorted({v[1] for v in dims})
    }
    originals = []
    for item, (name, k, n) in zip(model, dims):
        mod = item[name]
        assert torch.equal(mod.weight, kernel_weight(mod).t())
        originals.append(
            [
                (linear(xs[k][:rows], mod.weight), xs[k][:rows] @ kernel_weight(mod))
                for rows in buckets
            ]
        )
    shared = share_frozen_kmajor_weights(model, NAMES)
    after = footprint(model)
    assert (
        shared
        == before[1] - after[1]
        == sum(k * n * 2 for name, k, n in dims if name in NAMES)
    )
    measured = 0
    count = 0
    changed = 0
    for j, (item, (name, k, n)) in enumerate(zip(model, dims)):
        mod = item[name]
        same = mod.weight.data_ptr() == kernel_weight(mod).data_ptr()
        assert same == (name in NAMES)
        changed += int(same)
        for rows, (a, b) in zip(buckets, originals[j]):
            x = xs[k][:rows]
            y = mod.quant_method.apply(mod, x) if same else linear(x, mod.weight)
            z = x @ kernel_weight(mod)
            assert torch.equal(y.view(torch.int16), a.view(torch.int16))
            assert torch.equal(z.view(torch.int16), b.view(torch.int16))
            measured += a.numel()
            count += 1
    assert share_frozen_kmajor_weights(model, NAMES) == 0
    # Check that a graph with both layouts sees the same registered storage.
    fused = Pair(model[4]["gate_up_proj"])
    x = xs[8192][:8]
    result = torch.export.export(fused, (x,), strict=True).module()(x)
    assert all(torch.equal(v, ref) for v, ref in zip(result, originals[4][1]))
    return dict(
        seed=seed,
        fc_width=width,
        layouts=len(dims),
        redirected=changed,
        bytes_shared=shared,
        native=native,
        before=before,
        after=after,
        bitwise_cases_each=count,
        bitwise_elements_each=measured,
        exported=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fc-width", type=int, default=5120)
    p.add_argument("--seed", type=int, default=8372)
    a = p.parse_args()
    print(json.dumps(run(a.fc_width, a.seed)))
