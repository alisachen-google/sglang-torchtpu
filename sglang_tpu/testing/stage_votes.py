"""A double of PPConsensusStore for tests that run every pipeline stage in one
process: what a stage publishes reaches stage zero some steps later, in the
order it was published."""

from __future__ import annotations

from collections import deque


class LaggedVoteStores:
    """``store(stage)`` is one stage's store. ``step()`` ends an iteration."""

    def __init__(self, stages: int, lag: int) -> None:
        self._maps = [{} for _ in range(stages)]
        self._lag = lag
        self._now = 0
        self._in_flight = deque()

    def store(self, stage: int) -> _Store:
        return _Store(self, stage)

    def step(self) -> None:
        self._now += 1
        while self._in_flight and self._in_flight[0][0] <= self._now:
            _, stage, key, value = self._in_flight.popleft()
            self._write(stage, key, value)

    def publish(self, stage: int, key: str, value: int | None) -> None:
        if stage == 0:
            self._write(stage, key, value)
        else:
            self._in_flight.append((self._now + self._lag, stage, key, value))

    def _write(self, stage: int, key: str, value: int | None) -> None:
        if value is None:
            self._maps[stage].pop(key, None)
        else:
            self._maps[stage][key] = value

    def collect(self, key: str) -> list:
        return [votes.get(key) for votes in self._maps]


class _Store:
    def __init__(self, stores: LaggedVoteStores, stage: int) -> None:
        self._stores, self._stage = stores, stage

    def __setitem__(self, key: str, value: int) -> None:
        self._stores.publish(self._stage, key, value)

    def pop(self, key: str) -> None:
        self._stores.publish(self._stage, key, None)

    def collect(self, key: str) -> list:
        assert self._stage == 0, "only stage zero collects"
        return self._stores.collect(key)
