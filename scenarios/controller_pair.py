"""Closed-loop CARLA ego against recorded non-reactive Town10 traffic."""

import json
import math
from dataclasses import replace

from .runner import sha256
from .schema import ScenarioSpec
from .timeline import signal_states
from .urban_carla import TownCarlaWorld, UrbanCarlaScenario


def ramp(request, previous, dt):
    """Limit rising positive demand to 1 m/s³. Never filter a braking request."""
    return min(request, max(0.0, previous) + dt)


class RecordedWorld(TownCarlaWorld, abstract=True):
    previous_request = 0.0

    def physical_actors(self):
        return ()

    def start_background(self, session):
        if session.map_sha256 != self.scene.reference["physical_map_sha256"]:
            raise ValueError("Physical map differs from source")
        if session.version != self.scene.reference["carla_version"]:
            raise ValueError("Simulator version differs from source")

    def advance_background(self, now):
        # No live NPC commands. actor_states reads the next sample after the tick.
        pass

    def actor_states(self):
        return self.scene.tracks[self.tick_index]

    def control_ego_state(self, cmd, dt=0.05):
        request = float(cmd.acceleration)
        if self.tick_index >= self.scene.start_step and self.scene.variant == "ramp":
            cmd = replace(cmd, acceleration=ramp(request, self.previous_request, dt))
        self.previous_request = float(cmd.acceleration)
        super().control_ego_state(cmd, dt)
        self.last_control["raw_acceleration"] = request


class CrossingReplay(UrbanCarlaScenario):
    world_class = RecordedWorld

    def __init__(self, spec, layout, reference, tracks, variant):
        super().__init__(spec, layout)
        if variant not in ("baseline", "ramp"):
            raise ValueError("Unexpected controller")
        self.reference, self.tracks, self.variant = reference, tracks, variant
        self.start_step = round(reference["crossing_trigger_s"] / spec.dt)

    def runtime_info(self, world):
        return dict(
            super().runtime_info(world),
            scope="AVLite/CARLA ego with fixed recorded traffic; crossing window only",
            background_policy="Nonreactive trace; geometric contacts only with participants",
            recorded_trace=self.reference["trace_sha256"],
            treatment_start_s=self.start_step * self.spec.dt,
            controller_arm=self.variant,
            free_traffic=False,
            replay_mode="fixed_background",
        )


def load_trial(folder, port):
    run = folder / "run"
    reference = json.loads((run / "result.json").read_text())
    document = json.loads((run / "manifest.json").read_text())
    data = document["scenario"]
    layout = json.loads((folder / "layout.json").read_text())
    trace = run / "trace.jsonl"
    if (
        sha256(trace) != reference["trace_sha256"]
        or reference["status"] != "passed"
        or data["dt"] != 0.1
        or layout["target_crossing"] != "1139"
        or layout["walker_trial"] != reference["walker_trial"]
    ):
        raise ValueError("Incompatible or corrupt source")
    for key in ("map", "route"):
        asset = run / data[key]
        if sha256(asset) != document["assets"][data[key]]:
            raise ValueError(f"Changed {key}")
        data[key] = str(asset.resolve())
    data["carla"].update(host="127.0.0.1", port=port, no_rendering=True)
    data["duration"] = round(reference["crossing_trigger_s"] + 32, 1)
    data["criteria"]["require_completion"] = False
    spec = ScenarioSpec.model_validate(data)
    tracks = []
    expected = sorted((a.id, a.kind) for a in spec.actors)
    with trace.open() as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            if index > round(spec.duration / spec.dt):
                break
            if (
                not math.isclose(row["time"], index * spec.dt, abs_tol=1e-8)
                or sorted((a["id"], a["kind"]) for a in row["actors"]) != expected
                or row["signals"] != signal_states(spec, index * spec.dt)
            ):
                raise ValueError(f"Invalid recorded frame {index}")
            tracks.append(row["actors"])
    if len(tracks) != round(spec.duration / spec.dt) + 1:
        raise ValueError("Recording ends before measurement horizon")
    return spec, layout, reference, tracks
