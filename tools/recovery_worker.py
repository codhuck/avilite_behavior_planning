"""Run the local nuPlan model in its own Python environment."""

import hashlib
import json
import os
import select
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def reference(source):
    """Sample the already chosen corridor at the observed speed, in ego coordinates."""
    route, (x, y, h), tensors = source
    speed = float(tensors["ego_current_state"][0, 4])
    c, s = np.cos(h), np.sin(h)
    dx = speed * c * np.arange(1, 31) * 0.1
    dy = np.interp(x + dx, *route.path.T) - y
    return np.c_[dx * c + dy * s, dy * c - dx * s].tolist()


class ModelWorker:
    def __init__(self, python, root):
        self.folder = TemporaryDirectory()
        self.inputs = Path(self.folder.name) / "scene.npz"
        self.output = self.inputs.with_suffix(".npy")
        script = Path(__file__).with_name("sample_switch_path.py")
        checkpoint = root / "checkpoints"
        self.hashes = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                script,
                checkpoint / "args.json",
                checkpoint / "model.pth",
                root / "diffusion_planner/research/refresh_sampler.py",
                script.parents[1] / "planning/motion_diffusion.py",
            )
        }
        self.proc = subprocess.Popen(
            [python, "-u", script, checkpoint],
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=dict(os.environ, PYTHONPATH=str(root)),
        )
        try:
            if not self.receive().get("ready"):
                raise RuntimeError("Invalid model startup")
        except BaseException:
            self.close()
            raise

    def receive(self):
        while select.select([self.proc.stdout], [], [], 45)[0]:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Diffusion Planner exited")
            if line.startswith("@motion@"):
                return json.loads(line[len("@motion@") :])
        raise TimeoutError("Diffusion Planner did not respond")

    def send(self, **packet):
        self.proc.stdin.write(json.dumps(packet, allow_nan=False) + "\n")
        self.proc.stdin.flush()
        return self.receive()

    def start(self, mode, seed, stamp, source, ids):
        self.guided = mode.startswith("guided_")
        self.mode = mode.removeprefix("guided_")
        np.savez(self.inputs, **source[2])
        return self.send(
            stage="start",
            mode=self.mode,
            seed=seed,
            stamp=stamp,
            file=str(self.inputs),
            pose=source[1],
            reference=reference(source) if self.guided else None,
            ids=ids,
        )

    def complete(self, stamp, source, ids):
        if self.mode == "refresh":
            np.savez(self.inputs, **source[2])
        reply = self.send(
            stage="complete",
            stamp=stamp,
            file=str(self.inputs),
            pose=source[1],
            reference=reference(source) if self.guided else None,
            ids=ids,
            output=str(self.output),
        )
        return reply, np.load(self.output, allow_pickle=False)

    def cancel(self):
        if not self.send(stage="cancel").get("cancelled"):
            raise RuntimeError("Unexpected cancellation response")

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()
        self.folder.cleanup()
