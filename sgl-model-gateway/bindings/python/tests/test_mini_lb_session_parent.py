"""Sub-agent conversations route with their trajectory's root (SGLANG_MINI_LB_SESSION_PARENT_HEADER)."""

from sglang_router.mini_lb import _BalancedPins, _hash_score, _SessionRoots

URLS = ["http://p0", "http://p1"]


class _Clock:
    def __call__(self):
        return 0.0


def test_child_takes_the_parents_root_and_keeps_it():
    roots = _SessionRoots()
    assert roots.root("main", None) == "main"
    assert roots.root("sub1", "main") == "main"
    assert roots.root("sub1", None) == "main"  # a later request without the header
    assert roots.root("subsub", "sub1") == "main"  # a sub-agent of a sub-agent
    assert roots.root("other", None) == "other"
    assert roots.root("self", "self") == "self"


def test_a_child_seen_before_its_parent_still_lands_on_the_parents_key():
    roots = _SessionRoots()
    assert roots.root("sub", "main") == "main"
    assert roots.root("main", None) == "main"


def test_memory_is_bounded_oldest_child_first():
    roots = _SessionRoots(max_entries=3)
    for i in range(5):
        roots.root(f"c{i}", "main")
    assert list(roots._root) == ["c2", "c3", "c4"]
    assert roots.root("c0", None) == "c0"  # forgotten: routes by its own id again


def test_a_trajectory_with_sub_agents_is_one_pin_on_one_engine():
    roots, pins = _SessionRoots(), _BalancedPins(600.0, _Clock())
    where = {}
    for t in range(104):
        main = f"main{t}"
        where[main] = pins.pick(roots.root(main, None), URLS)
        for c in range(9):
            child = f"sub{t}.{c}"
            assert pins.pick(roots.root(child, main), URLS) == where[main]
    assert sorted(pins.counts().values()) == [52, 52]  # trajectories, not conversations


def test_by_their_own_ids_sub_agents_leave_the_parents_engine():
    # what the header fixes: by its own id a sub-agent hashes independently of its parent
    away = 0
    for t in range(104):
        home = max(URLS, key=lambda u: _hash_score(f"main{t}", u))
        for c in range(9):
            away += max(URLS, key=lambda u: _hash_score(f"sub{t}.{c}", u)) != home
    assert 0.35 < away / (104 * 9) < 0.65


def test_routing_key_reads_both_headers(monkeypatch):
    import sglang_router.mini_lb as lb

    class _Req:
        def __init__(self, headers):
            self.headers = headers

    monkeypatch.setattr(lb, "_SESSION_HASH_HEADER", "X-Correlation-ID")
    monkeypatch.setattr(lb, "_SESSION_PARENT_HEADER", "X-Dynamo-Parent-Session-ID")
    monkeypatch.setattr(lb, "_session_roots", lb._SessionRoots())
    child = {"X-Correlation-ID": "sub", "X-Dynamo-Parent-Session-ID": "main"}
    assert lb._routing_key(None, _Req({"X-Correlation-ID": "main"})) == "main"
    assert lb._routing_key(None, _Req(child)) == "main"
    assert lb._routing_key("explicit", _Req(child)) == "explicit"
    assert lb._routing_key(None, _Req({})) is None
    monkeypatch.setattr(lb, "_SESSION_PARENT_HEADER", "")  # unset: own id, as before
    monkeypatch.setattr(lb, "_session_roots", lb._SessionRoots())
    assert lb._routing_key(None, _Req(child)) == "sub"
