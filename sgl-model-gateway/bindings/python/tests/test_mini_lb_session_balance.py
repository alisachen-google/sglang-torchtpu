"""Count-balanced session pins of the mini-lb (SGLANG_MINI_LB_SESSION_BALANCE_WINDOW_S)."""

from sglang_router.mini_lb import _BalancedPins, _hash_score

URLS = ["http://p0", "http://p1", "http://p2", "http://p3"]


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_sessions_spread_evenly_and_stay_pinned():
    clock = _Clock()
    pins = _BalancedPins(600.0, clock)
    first = {f"s{i}": pins.pick(f"s{i}", URLS) for i in range(208)}
    assert sorted(pins.counts().values()) == [52, 52, 52, 52]
    clock.t = 100.0
    assert {k: pins.pick(k, URLS) for k in first} == first


def test_hash_alone_is_uneven_on_the_same_keys():
    counts = {u: 0 for u in URLS}
    for i in range(208):
        counts[max(URLS, key=lambda u: _hash_score(f"s{i}", u))] += 1
    assert max(counts.values()) - min(counts.values()) > 0


def test_deterministic_given_arrival_order():
    a = _BalancedPins(600.0, _Clock())
    b = _BalancedPins(600.0, _Clock())
    keys = [f"k{i}" for i in range(50)]
    assert [a.pick(k, URLS) for k in keys] == [b.pick(k, URLS) for k in keys]


def test_idle_sessions_stop_counting_and_new_ones_fill_the_gap():
    clock = _Clock()
    pins = _BalancedPins(60.0, clock)
    for i in range(8):
        pins.pick(f"old{i}", URLS)
    clock.t = 50.0
    keep = [k for k, (url, _) in pins._pins.items() if url == URLS[0]]
    for k in keep:
        pins.pick(k, URLS)
    clock.t = 100.0  # every old session not on p0 is now past the window
    new = [pins.pick(f"new{i}", URLS) for i in range(6)]
    assert URLS[0] not in new and len(keep) == 2
    assert sorted(pins.counts().values()) == [2, 2, 2, 2]


def test_repins_when_the_engine_leaves():
    pins = _BalancedPins(600.0, _Clock())
    url = pins.pick("s", URLS)
    rest = [u for u in URLS if u != url]
    moved = pins.pick("s", rest)
    assert moved in rest and pins.pick("s", rest) == moved
