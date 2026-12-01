"""Use core observation identities when available, with a stock-AVLite fallback.

The shared API is a local proposal. Missing or broken dependencies inside an
installed core API must surface instead of silently creating incompatible types.
"""

from importlib.util import find_spec

if find_spec("avlite.c50_common.c57_environment_observations") is None:
    from .environment_fallback import (
        CROSSING_OBSERVATIONS,
        SIGNAL_OBSERVATIONS,
        CrossingOccupancy,
        EnvironmentMarker,
        EnvironmentObservation,
        ObservationCapability,
        TrafficSignal,
    )
else:
    from avlite.c50_common.c57_environment_observations import (
        EnvironmentMarker,
        EnvironmentObservation,
        ObservationCapability,
    )
    from avlite.c50_common.c58_road_observations import (
        CROSSING_OBSERVATIONS,
        SIGNAL_OBSERVATIONS,
        CrossingOccupancy,
        TrafficSignal,
    )

__all__ = [
    "CROSSING_OBSERVATIONS",
    "SIGNAL_OBSERVATIONS",
    "CrossingOccupancy",
    "EnvironmentMarker",
    "EnvironmentObservation",
    "ObservationCapability",
    "TrafficSignal",
]
