"""Agreement across the stages of a pipeline-parallel prefill, for the offload
to decode DRAM.

Why: every stage holds its own layers of a branch in its own host pool and its
     transfers settle on its own clock, but a tree may change only in a step
     every stage takes. The stages reach an iteration at different times, so
     a blocking collective (rank_lockstep.RankLockstep, the tensor-parallel
     case) would stall the pipeline.
How: as the pipeline agrees on the transfers it releases. Each stage publishes
     its votes to stage zero's store (pp_consensus_store.PPConsensusStore) when
     they change. In every iteration stage zero takes the votes all stages
     hold, adds them under marked keys to the release consensus it passes down
     the pipeline, and every stage applies them at the same point of that same
     iteration (dram_offload_hooks._get_prefill_transferred_ids).

Rules for the workers that vote this way (stage_prefill_workers.py):

- Stage zero may read a vote some iterations after it was cast, and the tree
  changes in between. Vote only on local facts that cannot revert (a message
  arrived, a read settled, a registration was accepted) and keep casting them
  in every iteration.
- Whatever depends on the tree is decided when the verdict is applied, from
  the tree as it is then: every stage is at the same point of the same
  sequence of tree changes there. Nothing is locked before a verdict.
- A verdict repeats while its votes stand, so applying one is idempotent.

No transport and no torch here: the store is passed in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Set

# Keeps the offload's keys apart from the integer vote ids of the release
# consensus they travel with.
MARK = "dram-offload:"

# A vote every stage must cast -> the vote that is true if any stage casts it
# with the first. A stage publishes the two as one value, so stage zero never
# sees the first without its companion.
_COMPANIONS = {
    "push!": "push-",
    "recall=": "recall+",
    "recall!": "recall-",
    "recall@": "recall~",
}


def _companion(name: str) -> str:
    for prefix, companion in _COMPANIONS.items():
        if name.startswith(prefix):
            return companion + name[len(prefix) :]
    return ""


@dataclass
class Votes:
    """One stage's votes in one iteration: ``all_of`` holds only if every
    stage casts it, ``any_of`` if any stage does. Every name of ``any_of`` is
    the companion of one in ``all_of`` (``_COMPANIONS``)."""

    all_of: Set[str] = field(default_factory=set)
    any_of: Set[str] = field(default_factory=set)


@dataclass(frozen=True)
class Verdict:
    """What stage zero decided in an iteration."""

    all_of: frozenset = frozenset()
    any_of: frozenset = frozenset()

    @classmethod
    def of(cls, consensus: Mapping[Any, bool]) -> Verdict:
        """The offload's part of a release consensus."""
        decided = {
            key[len(MARK) :]: flag
            for key, flag in consensus.items()
            if isinstance(key, str) and key.startswith(MARK)
        }
        return cls(
            frozenset(decided),
            frozenset(_companion(name) for name, flag in decided.items() if flag),
        )


class StageBallot:
    """One stage's standing votes. ``store``: a PPConsensusStore."""

    def __init__(self, store: Any, *, stage: int, stages: int) -> None:
        self._store = store
        self._stages = stages
        self.decides = stage == 0
        self._cast: Dict[str, int] = {}

    def cast(self, votes: Votes) -> None:
        """Replace the standing votes; only what changed is published."""
        self.extend(votes)
        for name in self._cast.keys() - votes.all_of:
            self._store.pop(name)
            del self._cast[name]

    def extend(self, votes: Votes) -> None:
        """Publish additional facts without withdrawing unrelated votes.

        The next regular cast still replaces the entire ballot. In particular,
        the same value in that cast needs no second store update.
        """
        for name in votes.all_of:
            value = int(_companion(name) in votes.any_of)
            if self._cast.get(name) != value:
                self._store[name] = value
                self._cast[name] = value

    def decide(self) -> Dict[str, bool]:
        """Stage zero: the votes every stage holds, as marked entries; True if
        any stage cast the companion too."""
        verdict = {}
        for name in sorted(self._cast):
            values = self._store.collect(name)
            if len(values) == self._stages and None not in values:
                verdict[MARK + name] = any(values)
        return verdict
