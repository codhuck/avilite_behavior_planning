"""Single owned process for straight-corridor moving maneuver search."""

import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from ..planning.moving_handover import MovingPlan


class MovingPlanWorker:
    def __init__(self, timeout=8.0):
        if not 0 < timeout <= 60:
            raise ValueError("Invalid worker timeout")
        self.timeout = timeout
        self.process = self.directory = self.log = None
        self.request = None
        self.started = None

    @property
    def busy(self) -> bool:
        return self.process is not None

    def start(self, request: dict) -> str:
        if self.busy:
            raise RuntimeError("One worker already active")
        detached = json.loads(json.dumps(request, allow_nan=False))
        detached["request_id"] = uuid.uuid4().hex
        self.directory = tempfile.TemporaryDirectory(prefix="avlite-moving-")
        root = Path(self.directory.name)
        self.request = detached
        (root / "request.json").write_text(json.dumps(detached, allow_nan=False))
        self.log = (root / "worker.log").open("w")
        env = os.environ.copy()
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            env[name] = "1"
        env["PYTHONPATH"] = os.pathsep.join(str(Path(p).resolve()) for p in sys.path if p)
        script = Path(__file__).resolve().parents[1] / "tools/compute_moving_worker.py"
        self.started = time.perf_counter()
        try:
            self.process = subprocess.Popen(
                [sys.executable, str(script), str(root)],
                stdin=subprocess.DEVNULL,
                stdout=self.log,
                stderr=subprocess.STDOUT,
                env=env,
            )
        except BaseException:
            self.close()
            raise
        return detached["request_id"]

    def poll(self) -> dict | None:
        if not self.busy:
            return None
        elapsed = time.perf_counter() - self.started
        if self.process.poll() is None:
            if elapsed < self.timeout:
                return None
            self.close()
            return dict(status="timeout", wall_seconds=elapsed, plan=None)
        try:
            path = Path(self.directory.name) / "result.json"
            if self.process.returncode != 0 or not path.exists() or path.stat().st_size > 2_000_000:
                raise ValueError("Worker exited without bounded response")
            response = json.loads(path.read_text())
            for key in ("request_id", "generation", "world", "frame", "task"):
                if response.get(key) != self.request[key]:
                    raise ValueError("Response identity mismatch")
            status = response["status"]
            if status not in {"ready", "infeasible"}:
                raise ValueError("Unknown response status")
            plan = MovingPlan(**response["plan"]) if status == "ready" else None
            if plan is not None and any(
                getattr(plan, key) != self.request[key]
                for key in ("request_id", "generation", "world", "frame", "task")
            ):
                raise ValueError("Plan identity mismatch")
            return dict(
                status=status, plan=plan, wall_seconds=elapsed, search=response.get("search", {})
            )
        except (ValueError, TypeError, KeyError, OSError):
            return dict(status="error", plan=None, wall_seconds=elapsed)
        finally:
            self.close()

    def close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=1)
        self.process = None
        if self.log is not None:
            self.log.close()
        self.log = None
        if self.directory is not None:
            self.directory.cleanup()
        self.directory = None
