"""MiniLB's session_hash policy: every request of one session goes to the same
prefill and the same decode, and the session header reaches the engines."""

import asyncio
import random

import pytest
from sglang_router import mini_lb
from sglang_router.launch_router import parse_router_args
from sglang_router.mini_lb_policy import SessionHashPolicy
from sglang_router.router_args import RouterArgs

PREFILLS = ["http://p1:30000", "http://p2:30000"]
DECODES = ["http://d1:30000", "http://d2:30000", "http://d3:30000"]


def _lb(policy="session_hash", header="X-Correlation-ID"):
    return mini_lb.MiniLoadBalancer(
        RouterArgs(
            pd_disaggregation=True,
            mini_lb_policy=policy,
            mini_lb_session_header=header,
            prefill_urls=[(url, 8998 + i) for i, url in enumerate(PREFILLS)],
            decode_urls=list(DECODES),
        )
    )


@pytest.mark.unit
def test_one_session_keeps_its_prefill_and_its_decode():
    policy = SessionHashPolicy(rng=random.Random(0))
    for key in (f"conv-{i}" for i in range(50)):
        first = policy.select(
            prefill_urls=PREFILLS, decode_urls=DECODES, routing_key=key
        )
        for _ in range(5):
            assert (
                policy.select(
                    prefill_urls=PREFILLS, decode_urls=DECODES, routing_key=key
                )
                == first
            )


@pytest.mark.unit
def test_sessions_spread_and_an_engine_leaving_moves_only_its_own():
    policy = SessionHashPolicy()
    keys = [f"conv-{i}" for i in range(400)]
    before = {k: policy.pick(DECODES, k) for k in keys}
    counts = {url: sum(v == url for v in before.values()) for url in DECODES}
    assert min(counts.values()) > 80, counts
    after = {k: policy.pick(DECODES[:2], k) for k in keys}
    assert all(after[k] == before[k] for k in keys if before[k] != DECODES[2])


@pytest.mark.unit
def test_a_request_without_a_key_is_spread_uniformly():
    policy = SessionHashPolicy(rng=random.Random(1))
    picks = {policy.pick(PREFILLS, None) for _ in range(50)}
    assert picks == set(PREFILLS)


@pytest.mark.unit
def test_select_pair_routes_one_session_to_one_pair():
    load_balancer = _lb()
    assert load_balancer.affinity_policy is None
    pairs = {load_balancer.select_pair(routing_key="conv-7") for _ in range(10)}
    assert len(pairs) == 1
    prefill, port, _ = pairs.pop()
    assert port == 8998 + PREFILLS.index(prefill)


@pytest.mark.unit
def test_the_session_header_routes_and_becomes_the_session_id(monkeypatch):
    load_balancer = _lb()
    monkeypatch.setattr(mini_lb, "lb", load_balancer)
    monkeypatch.setattr(load_balancer, "start_load_polling", lambda: None)
    sent = []

    async def generate(request, prefill, decode, endpoint):
        sent.append((request, prefill, decode))
        return mini_lb.ORJSONResponse(content={})

    monkeypatch.setattr(load_balancer, "generate", generate)
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    with TestClient(mini_lb.app) as client:
        for _ in range(3):
            client.post(
                "/v1/chat/completions",
                json={"messages": []},
                headers={"X-Correlation-ID": "conv-9"},
            )
        client.post(
            "/v1/chat/completions",
            json={"messages": [], "session_id": "mine"},
            headers={"X-Correlation-ID": "conv-9"},
        )
        client.post(
            "/generate", json={"text": "x"}, headers={"X-Correlation-ID": "conv-9"}
        )
    assert {(p, d) for _, p, d in sent} == {
        load_balancer.select_pair(routing_key="conv-9")[::2]
    }
    assert [r.get("session_id") for r, _, _ in sent] == ["conv-9"] * 3 + ["mine", None]


@pytest.mark.unit
def test_without_the_flag_nothing_is_added(monkeypatch):
    load_balancer = _lb(policy="random", header=None)
    monkeypatch.setattr(mini_lb, "lb", load_balancer)
    seen = []

    async def generate(request, prefill, decode, endpoint):
        seen.append(request)
        return mini_lb.ORJSONResponse(content={})

    monkeypatch.setattr(load_balancer, "generate", generate)
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    with TestClient(mini_lb.app) as client:
        client.post(
            "/v1/chat/completions",
            json={"messages": []},
            headers={"X-Correlation-ID": "conv-9"},
        )
    assert "session_id" not in seen[0]


@pytest.mark.unit
def test_cli_flags():
    args = parse_router_args(
        [
            "--mini-lb",
            "--mini-lb-policy",
            "session_hash",
            "--mini-lb-session-header",
            "X-Correlation-ID",
            "--pd-disaggregation",
            "--prefill",
            PREFILLS[0],
            "--decode",
            DECODES[0],
        ]
    )
    assert args.mini_lb_policy == "session_hash"
    assert args.mini_lb_session_header == "X-Correlation-ID"
    assert mini_lb.MiniLoadBalancer(args).hash_policy is not None
    assert parse_router_args(["--mini-lb"]).mini_lb_session_header is None
