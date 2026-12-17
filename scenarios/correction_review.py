"""Held-out curves with an optional veto after the normal AVLite path checks."""

from dataclasses import dataclass

import numpy as np

from ..planning.correction_review import evaluate
from .curve_refresh import CurveCase, CurveFixture


@dataclass(frozen=True)
class ReviewCase(CurveCase):
    variant: int = 0


def cases():
    for bypass in (False, True):
        for side in (1, -1):
            for variant in (0, 1):
                seed = 97000 + 100 * int(bypass) + 10 * int(side < 0) + variant
                name = ("pass" if bypass else "turn") + f"-{seed}"
                yield ReviewCase(name, seed, bypass, side, (3.25, 2.95)[variant], variant=variant)


def geometry(case):
    s = np.arange(0.0, 54.1, 0.25)
    if case.bypass:

        def smooth(u):
            u = np.clip(u, 0.0, 1.0)
            return u**3 * (10 - 15 * u + 6 * u * u)

        shift = smooth((s - 1) / 20) - smooth((s - 29) / (19 + case.variant))
        return np.c_[s, case.side * (4.4 + case.variant * 0.2) * shift]
    # Alternating curvature and a shallower, later single arc. Both fit the test pad.
    a = (
        0.63 * np.sin(np.pi * np.clip((s - 3) / 48, 0, 1))
        if not case.variant
        else np.clip((s - 8) / 35, 0, 0.92)
    )
    h = (a[1:] + a[:-1]) / 2
    return np.c_[
        np.r_[0.0, np.cumsum(0.25 * np.cos(h))], case.side * np.r_[0.0, np.cumsum(0.25 * np.sin(h))]
    ]


class ReviewFixture(CurveFixture):
    def __init__(self, case, enabled, *, development=False):
        super().__init__(case, nominal=None if development else geometry(case))
        self.development = development
        self.enabled = enabled
        self.review = None

    def car(self, s, d, speed, actor_id):
        # Shift the first encounter into the initial correction window on variant 0.
        if not self.development and actor_id == 3 and self.spec.variant == 0:
            s = 48
        return super().car(s, d, speed, actor_id)

    def compare(self, *args):
        self.review = evaluate(*args)
        return self.review["reason"] if self.enabled else "clear"

    def refine(self, xy, source, request_id):
        return super().refine(xy, source, request_id, review=self.compare)
