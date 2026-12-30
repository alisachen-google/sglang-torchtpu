# SPDX-License-Identifier: Apache-2.0
"""CPU parity checks for the TPU scheduler's vector comparison."""

from array import array
from unittest.mock import Mock

import pytest
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.plugins.hook_registry import HookType, _wrap_fn
from sglang.test.ci.ci_register import register_cpu_ci

from sglang_tpu.hooks.radix_compare import compare_long_keys, hook_specs

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_ORIGINAL = RadixKey.match_at
_COMPARE = _wrap_fn(_ORIGINAL, compare_long_keys, HookType.AROUND)


@pytest.mark.parametrize("pos", [0, 255, 256, 4095, 4096, 69631, 69632, 140017, None])
@pytest.mark.parametrize("page", [1, 16, 256])
def test_first_difference_at_block_boundaries(pos, page):
    n, offset = 140018, 37
    raw = array("q", [-(1 << 63), (1 << 63) - 1]) * (n // 2)
    other = array("q", [0]) * offset + raw
    if pos is not None:
        other[offset + pos] ^= 1 << 40
    left = RadixKey(raw, extra_key="lora", cache_salt="tenant")
    right = RadixKey(other, extra_key="lora", cache_salt="tenant")
    expected = _ORIGINAL(left, right, offset, page)
    assert expected == (n if pos is None else pos) // page * page
    assert _COMPARE(left, right, offset=offset, page_size=page) == expected


@pytest.mark.parametrize("limit", [0, 255, 256, 257, 2047, 4096, 6400, 18000, None])
@pytest.mark.parametrize("side", ["source", "destination"])
def test_logical_length(limit, side):
    raw = array("q", range(8192))
    other = array("q", [0]) * 127 + raw
    left = RadixKey(raw, limit=limit if side == "source" else None)
    right = RadixKey(other, limit=limit if side == "destination" else None)
    if len(right) < 127:
        with pytest.raises(IndexError):
            _COMPARE(left, right, 127, 7)
    else:
        assert _COMPARE(left, right, 127, 7) == _ORIGINAL(left, right, 127, 7)


@pytest.mark.parametrize("storage", ["i", "Q", "d", "q"])
def test_fallback(storage):
    # Bigram mode and other element formats must keep core semantics.
    key = RadixKey(array(storage, range(8192)), is_bigram=storage == "q")
    original = Mock(wraps=_ORIGINAL)
    result = compare_long_keys(original, key, key, 12, 16)
    assert result == _ORIGINAL(key, key, 12, 16)
    original.assert_called_once_with(key, key, 12, 16)


@pytest.mark.parametrize("offset", [-1, 513])
def test_invalid_offset(offset):
    key = RadixKey(array("q", range(512)))
    with pytest.raises(IndexError):
        _COMPARE(key, key, offset)


@pytest.mark.parametrize("field", ["extra_key", "cache_salt", "is_bigram"])
def test_incompatible_keys(field):
    a = RadixKey(array("q", range(4096)))
    b = RadixKey(a.token_ids, **{field: True if field == "is_bigram" else "other"})
    with pytest.raises(ValueError):
        _COMPARE(a, b, 0)


def test_no_retained_view_or_cached_match():
    raw = array("q", range(200000))
    left, right = RadixKey(raw), RadixKey(raw[:])
    fail = Mock(side_effect=AssertionError("unexpected fallback"))
    assert compare_long_keys(fail, left, right, 0) == 200000
    # A persistent buffer export prevents a Python array from changing size.
    right.token_ids.append(12)
    left.token_ids.append(14)
    assert compare_long_keys(fail, left, right, 0) == 200000
    right.token_ids[43] = -9
    assert compare_long_keys(fail, left, right, 0) == 43


def test_spec():
    assert hook_specs() == [
        (
            "sglang.srt.mem_cache.radix_cache.RadixKey.match_at",
            compare_long_keys,
            HookType.AROUND,
        )
    ]


@pytest.mark.parametrize("limit", [255, 256, 257, 511, 512])
@pytest.mark.parametrize("pos", [0, 255, 256, 511])
def test_last_partial_page_never_counts(limit, pos):
    a = array("q", range(1024))
    b = array("q", [-1]) + a
    b[1 + pos] ^= 1
    left, right = RadixKey(a, limit=limit), RadixKey(b)
    assert _COMPARE(left, right, 1, 256) == _ORIGINAL(left, right, 1, 256)
