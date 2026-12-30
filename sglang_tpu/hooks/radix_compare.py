# SPDX-License-Identifier: Apache-2.0
"""Compare long, contiguous token spans without copying both slices.

Why: TPU admission can traverse the same long edge on multiple scheduler ticks.
How: HookType.AROUND on RadixKey.match_at compares signed 64-bit tokens in
     blocks and rounds the first mismatch down to a complete KV page.
Upstream PR or issue: pending CPU and TPU validation on this draft.
Remove when: core provides vectorized comparison for integer token buffers.
"""

from array import array

import numpy as np

from sglang.srt.plugins.hook_registry import HookType

# Probe a short prefix first to keep early divergences cheap. Subsequent
# blocks bound temporary storage to 64 KiB even for million-token requests.
_PROBE = 4096
_BLOCK = 65536


def compare_long_keys(original, self, other, offset, page_size=1):
    """Use native int64 views only during this comparison, retaining no keys."""
    a, b = self.token_ids, other.token_ids
    if (
        type(a) is not array
        or type(b) is not array
        or a.typecode != "q"
        or b.typecode != "q"
        or a.itemsize != 8
        or self.is_bigram
        or other.is_bigram
        or type(offset) is not int
        or offset < 0
        or type(page_size) is not int
        or page_size < 1
    ):
        return original(self, other, offset, page_size)
    size = min(len(self), len(other) - offset)
    if size < 0:
        return original(self, other, offset, page_size)

    self._check_compatible(other)
    # Partial pages can never be returned. Handle one short page directly
    # to avoid paying the NumPy setup cost at shallow splits.
    size -= size % page_size
    if size == 0:
        return 0
    if size == page_size and size <= _PROBE:
        return size if a[:size] == b[offset : offset + size] else 0
    left = np.frombuffer(a, dtype=np.int64, count=size)
    right = np.frombuffer(b, dtype=np.int64, count=size, offset=offset * b.itemsize)
    start, stop = 0, min(size, _PROBE)
    while start < size:
        mismatch = np.not_equal(left[start:stop], right[start:stop])
        index = int(mismatch.argmax())
        if mismatch[index]:
            return (start + index) // page_size * page_size
        start = stop
        stop = min(size, start + _BLOCK)
    return size // page_size * page_size


def hook_specs():
    return [
        (
            "sglang.srt.mem_cache.radix_cache.RadixKey.match_at",
            compare_long_keys,
            HookType.AROUND,
        )
    ]
