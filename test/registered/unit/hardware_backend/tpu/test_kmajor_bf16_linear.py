"""K-major bf16 copies of a draft's linears (kmajor_bf16_linear.py)."""

import unittest

import torch

from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.kmajor_bf16_linear import (
    KMAJOR_SCALE,
    KMAJOR_WEIGHT,
    install_kmajor_bf16_linears,
    kernel_scale,
    kernel_weight,
    kmajor_bf16,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _sglang_linear(out_features: int, in_features: int) -> LinearBase:
    """An unquantized sglang linear, built without the parallel runtime context."""
    layer = LinearBase.__new__(LinearBase)
    torch.nn.Module.__init__(layer)
    layer.weight = torch.nn.Parameter(
        torch.randn(out_features, in_features).to(torch.bfloat16), requires_grad=False
    )
    layer.quant_method = UnquantizedLinearMethod()
    return layer


class TestKmajorBf16(unittest.TestCase):
    def test_copy_is_the_transposed_weight_padded_to_a_tile(self):
        weight = torch.randn(200, 64).to(torch.bfloat16)
        wk, scale = kmajor_bf16(weight)
        self.assertEqual((wk.dtype, tuple(wk.shape)), (torch.bfloat16, (64, 512)))
        self.assertTrue(torch.equal(wk[:, :200], weight.t()))
        self.assertEqual(float(wk[:, 200:].abs().max()), 0.0)
        self.assertEqual((scale.dtype, tuple(scale.shape)), (torch.float32, (1, 512)))
        self.assertTrue(bool((scale[:, :200] == 1).all()))
        self.assertTrue(bool((scale[:, 200:] == 0).all()))

    def test_widths_on_a_tile_are_not_padded(self):
        for n in (128, 256, 1280, 7168):
            wk, _ = kmajor_bf16(torch.zeros(n, 8, dtype=torch.bfloat16))
            self.assertEqual(tuple(wk.shape), (8, n))

    def test_product_equals_the_layers_own(self):
        weight = torch.randn(256, 128).to(torch.bfloat16)
        x = torch.randn(4, 128).to(torch.bfloat16)
        wk, scale = kmajor_bf16(weight)
        fused = (x.float() @ wk.float()) * scale
        own = torch.nn.functional.linear(x.float(), weight.float())
        self.assertTrue(torch.equal(fused, own))

    def test_install_reaches_sglang_linears_and_named_plain_linears(self):
        class Conv(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.kernel_projection = torch.nn.Linear(64, 128, bias=False)
                self.other = torch.nn.Linear(64, 128, bias=False)

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = _sglang_linear(128, 64)
                self.conv = Conv()

        block = Block()
        before = block.proj.weight.detach().clone()
        self.assertIsNone(kernel_weight(block.proj))
        count = install_kmajor_bf16_linears(block, ("kernel_projection",))
        self.assertEqual(count, 2)
        for layer in (block.proj, block.conv.kernel_projection):
            self.assertIn(KMAJOR_WEIGHT, layer._buffers)
            self.assertIn(KMAJOR_SCALE, layer._buffers)
            self.assertIs(kernel_weight(layer), layer._buffers[KMAJOR_WEIGHT])
            self.assertIs(kernel_scale(layer), layer._buffers[KMAJOR_SCALE])
        self.assertNotIn(KMAJOR_WEIGHT, block.conv.other._buffers)
        # The forward still runs on the layer's own weight.
        self.assertTrue(torch.equal(block.proj.weight, before))
        self.assertNotIn(KMAJOR_WEIGHT, block.proj.state_dict())

    def test_an_fp8_copy_takes_precedence(self):
        layer = torch.nn.Linear(8, 128, bias=False)
        install_kmajor_bf16_linears(torch.nn.Sequential(), ())
        fp8 = torch.zeros(8, 128)
        layer.register_buffer("fp8_w8k", fp8, persistent=False)
        layer.register_buffer("fp8_scale", torch.ones(1, 128), persistent=False)
        self.assertIs(kernel_weight(layer), fp8)
        self.assertIs(kernel_scale(layer), layer._buffers["fp8_scale"])


if __name__ == "__main__":
    unittest.main()
