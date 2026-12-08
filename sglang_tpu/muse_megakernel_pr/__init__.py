# SPDX-License-Identifier: Apache-2.0
"""Local: the megakernel package of sglang-torchtpu PR 2655 (head e93584098e plus the local
SGLANG_TPU_MUSE_SP_SIDE_EFFECTS switch), vendored beside muse_megakernel_v2 so that the serving
tree's wiring (muse_megakernel_v2/ops.py) can run its SP + EP prefill program
(SGLANG_TPU_MUSE_MK_SPEP_PR=1). It brings its own batched RPA (attention/pallas/batched_rpa_pr)
and gmm_v2 (moe/pallas/gmm_v2_pr.py); nothing else of the tree is replaced."""


def _jax_010_compat() -> None:
    """The package targets JAX 0.11; on 0.10 (the muse-disagg image) alias what moved."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if not hasattr(pltpu, "reciprocal") and hasattr(pl, "reciprocal"):
        pltpu.reciprocal = pl.reciprocal
    for name in ("semaphore_wait", "semaphore_signal", "semaphore_read", "DeviceIdType"):
        if not hasattr(pl, name) and hasattr(pltpu, name):
            setattr(pl, name, getattr(pltpu, name))


_jax_010_compat()
