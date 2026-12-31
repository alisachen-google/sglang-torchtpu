# SPDX-License-Identifier: Apache-2.0
"""Static slot mapping for draft captures on a buffered pipeline boundary."""

from __future__ import annotations

from typing import NamedTuple, Sequence

import torch


class AuxRelay(NamedTuple):
    # Global draft slot numbers, in the order requested by the draft. An
    # unsorted capture list need not put the earliest layers first.
    incoming: tuple[int, ...]
    outgoing: tuple[int, ...]

    @classmethod
    def for_stage(cls, layers: Sequence[int], start: int, end: int) -> AuxRelay:
        def before(stop: int) -> tuple[int, ...]:
            return tuple(i for i, layer in enumerate(layers) if layer < stop)

        return cls(before(start), before(end))

    def pack(
        self,
        incoming: torch.Tensor | None,
        captured: dict[int, torch.Tensor],
        hidden: int,
    ) -> torch.Tensor | None:
        if incoming is None:
            if self.incoming:
                raise ValueError("pipeline stage is missing incoming draft captures")
            slots = {}
        else:
            if incoming.shape[-1] != hidden * len(self.incoming):
                raise ValueError("unexpected incoming draft capture width")
            slots = dict(zip(self.incoming, torch.split(incoming, hidden, dim=-1)))
        slots.update(captured)
        if not self.outgoing:
            return None
        # Keep the packing inside the forward graph. At the final stage all
        # slots are present, including repeated and non-monotonic captures.
        return torch.cat([slots[i] for i in self.outgoing], dim=-1)
