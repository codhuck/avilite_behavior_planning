"""Post-study controls for a departing car and a stationary obstruction."""

from dataclasses import replace

import numpy as np
from shapely.geometry import LineString

from ..planning.departure_conflict import possible_departure
from .correction_review import ReviewFixture
from .curve_refresh import CurveFixture


class DepartureFixture(ReviewFixture):
    def context(self, ex):
        base = super().context(ex)
        pm = ex.pm
        if possible_departure(self.line, pm.ego_vehicle, pm.agent_vehicles):
            return replace(base, yield_required=True)
        return base


class StaticFixture(DepartureFixture):
    """Negative control. The initially stopped car never leaves."""

    def actors_at(self, now):
        return super().actors_at(min(now, 7.0))


class BayFixture(ReviewFixture):
    """Wide parking aisle with a parked vehicle on one side of the intended path."""

    def __init__(self, case, enabled, *, development=False):
        s = np.arange(0.0, 54.1, 0.25)
        # Lane center shifts gently around the bay. Both directions are tested.
        path = np.c_[s, case.side * 0.6 * np.sin(np.pi * np.clip((s - 2) / 23, 0.0, 1.0)) ** 2]
        CurveFixture.__init__(self, case, nominal=path)
        self.area = LineString(path).buffer(5.5)
        self.skills.drivable = self.area
        self.enabled = enabled
        self.development = False
        self.review = None

    def actors_at(self, now):
        if now < 1.45 - 1e-8:
            return []
        side = 1 if self.spec.variant == 0 else -1
        return [CurveFixture.car(self, 44, side * 3.1, 0.0, 3)]


class LateBayFixture(BayFixture):
    """A parked vehicle becomes visible near the far end of the aisle."""

    def actors_at(self, now):
        if now < 8.0:
            return []
        side = 1 if self.spec.variant == 0 else -1
        return [CurveFixture.car(self, 160, side * 3.1, 0.0, 3)]
