"""One bounded, isolated planning process with cancellation and request identity.

No live AVLite state is shared. Results cross the process boundary as JSON. The
worker is opt-in and is never started by plugin discovery or module import.
"""

import json
import math
import os
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from ..parking.precomputed import ParkingSolution


@dataclass(frozen=True)
class ComputeResult:
    request_id: str
    generation: int
    world_token: str
    option: str
    effort: str
    wall_seconds: float
    status: str
    solution: ParkingSolution | None = None
    reason: str = ""


class ParkingComputeWorker:
    """At most one process; timeout/cancel is recorded as right-censored work."""

    def __init__(self, timeout=20.0):
        if not math.isfinite(timeout) or not 0 < timeout <= 120:
            raise ValueError("Worker timeout must be in (0, 120] seconds")
        self.timeout = timeout
        self.process = self.directory = None
        self.started = None
        self.request = None
        self._log = None

    @property
    def busy(self):
        return self.process is not None

    @property
    def elapsed(self):
        return 0.0 if self.started is None else time.perf_counter() - self.started

    def start(self, snapshot):
        if self.busy:
            raise RuntimeError("A planning process is already owned")
        # JSON roundtrip detaches every input; reject NaN before spawning.
        request = json.loads(json.dumps(snapshot, allow_nan=False))
        if request["effort"] not in {"coarse", "full"}:
            raise ValueError("Unknown effort")
        request["request_id"] = uuid.uuid4().hex
        self.directory = tempfile.TemporaryDirectory(prefix="avlite-compute-")
        root = Path(self.directory.name)
        (root / "request.json").write_text(json.dumps(request, allow_nan=False))
        self._log = (root / "worker.log").open("w")
        env = os.environ.copy()
        # Avoid a tiny planning job creating a BLAS thread pool per subprocess.
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[key] = "1"
        # Reuse the parent's import roots (including an editable AVLite checkout).
        env["PYTHONPATH"] = os.pathsep.join(str(Path(p).resolve()) for p in sys.path if p)
        script = Path(__file__).resolve().parents[1] / "tools/compute_parking_worker.py"
        self.started = time.perf_counter()
        self.request = request
        try:
            self.process = subprocess.Popen(
                [sys.executable, str(script), str(root)],
                stdin=subprocess.DEVNULL,
                stdout=self._log,
                stderr=subprocess.STDOUT,
                env=env,
            )
        except BaseException:
            self._cleanup()
            raise
        return request["request_id"]

    def _result(self, status, solution=None, reason=""):
        r = self.request
        return ComputeResult(
            r["request_id"],
            r["generation"],
            r["world_token"],
            r["option"],
            r["effort"],
            max(self.elapsed, 1e-9),
            status,
            solution,
            reason,
        )

    def poll(self):
        if not self.busy:
            return None
        if self.process.poll() is None:
            if self.elapsed >= self.timeout:
                return self.cancel("timeout")
            return None
        try:
            path = Path(self.directory.name) / "result.json"
            if self.process.returncode != 0 or not path.exists():
                result = self._result("error", reason="worker_exit")
            elif path.stat().st_size > 8_000_000:
                result = self._result("error", reason="oversized_result")
            else:
                data = json.loads(path.read_text())
                if any(
                    data.get(k) != self.request[k]
                    for k in ("request_id", "generation", "world_token", "option", "effort")
                ):
                    raise ValueError("Worker response identity mismatch")
                if data["status"] not in {"ready", "infeasible", "error"}:
                    raise ValueError("Unknown worker status")
                solution = (
                    ParkingSolution(data["segments"], data.get("rear_offset", 0.0))
                    if data["status"] == "ready"
                    else None
                )
                if solution is not None and not math.isclose(
                    solution.rear_offset, self.request.get("rear_offset", 0.0), abs_tol=1e-9
                ):
                    raise ValueError("Worker geometry mismatch")
                result = self._result(data["status"], solution, data.get("reason", ""))
        except (ValueError, KeyError, TypeError, OSError):
            result = self._result("error", reason="invalid_worker_response")
        finally:
            self._cleanup()
        return result

    def cancel(self, reason="cancelled"):
        if not self.busy:
            return None
        result = self._result("cancelled", reason=reason)
        self.process.terminate()
        try:
            self.process.wait(timeout=0.1)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=1.0)
        self._cleanup()
        return result

    def _cleanup(self):
        if self._log is not None:
            self._log.close()
        if self.directory is not None:
            self.directory.cleanup()
        self.process = self.directory = self._log = None
        self.started = None

    def close(self):
        self.cancel("closed")


def solve_snapshot(data):
    """Worker-only search using a future pose, not the moving current vehicle."""
    import numpy as np
    from avlite.c10_perception.c11_perception_model import EgoState, PerceptionModel
    from avlite.c20_planning.c21_planning_model import GlobalPlan
    from avlite.c50_common.c54_trajectory_tracker import TrajectoryTracker
    from shapely import wkt

    from ..parking.planner import ParkingPlanner, ParkingRequest

    pose = data["entry_pose"]
    if len(pose) != 3 or not np.isfinite(pose).all():
        raise ValueError("Invalid future pose")
    ego = EgoState(
        x=pose[0], y=pose[1], theta=pose[2], velocity=0, length=data["length"], width=data["width"]
    )
    pm = PerceptionModel(ego_vehicle=ego)
    pm.simulation_time = 0.0
    request = ParkingRequest(
        tuple(data["goal"]),
        wkt.loads(data["bay"]),
        wkt.loads(data["drivable"]),
        data["parking_type"],
    )
    obstacles = [wkt.loads(p) for p in data["obstacles"]]
    path = [tuple(pose[:2]), (pose[0] + 0.1, pose[1])]
    route = GlobalPlan(
        path=path, velocity=[0.0, 0.0], trajectory=TrajectoryTracker(path=path, velocity=[0.0, 0.0])
    )
    planner = ParkingPlanner(route, pm)
    planner.rear_offset = float(data.get("rear_offset", 0.0))
    if not math.isfinite(planner.rear_offset) or not 0 <= planner.rear_offset < ego.length / 2:
        raise ValueError("Invalid rear axle offset")
    if data["effort"] == "coarse":
        planner.curve_start_scales = (0.35, 0.7)
        planner.curve_end_scales = (0.5,)
    elif data["effort"] != "full":
        raise ValueError("Unknown effort")
    planner.request_parking(request)
    planner.update_obstacles(obstacles, 0.0)
    planner.replan()
    if planner.poses is None:
        return None
    solution = planner.export_solution()
    solution.validate(request, ego, obstacles)
    return solution
