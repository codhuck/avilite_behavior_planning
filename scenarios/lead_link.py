"""Stopped post-outage association on the surveyed fork."""

import math
from dataclasses import replace

from ..perception.lead_link import LeadLink, passage
from .fork_recovery import ReturnTrial
from .fork_recovery import cases as previous

HZ = 20
HORIZON_S = 120


def cases(deadline=None):
    if deadline is not None and (not math.isfinite(deadline) or deadline < 0):
        raise ValueError("Invalid mission deadline")
    base = {c.name: c for c in previous()}
    loss = base["loss-recover"]
    for name, case in {
        "late": replace(loss, obstacle_at=7.0, link=True),
        "loss": loss,
        "repeat": loss,
        "mirror": replace(loss, side=1),
        "short": replace(loss, restore_at=15.0),
        "busy": replace(loss, departure=60.0),
        "closed": replace(loss, departure=HORIZON_S + 1, remove_at=HORIZON_S + 1),
        "open": base["persistent-recover"],
    }.items():
        case = replace(case, deadline=deadline)
        yield replace(case, name=name + "-linked")
        yield replace(case, name=name + "-original")


class LinkTrial(ReturnTrial):
    def __init__(self, case):
        super().__init__(case)
        self.linker = LeadLink(case.side) if case.name.endswith("-linked") else None

    def tick(self, **kwargs):
        row = super().tick(**kwargs)
        event = None
        if self.linker is not None:
            s = self.sensor

            def witness(old, new):
                return passage(s.frame["cloud"], s.frame["mount"], s.gate, old, new)

            event = self.linker.update(
                row, s.follow.pending, witness, missing=s.frame["cloud"] is None
            )
        row["lead_link"] = event
        return row
