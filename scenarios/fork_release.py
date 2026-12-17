"""Cruise allowance after releasing a lead vehicle on the original corridor."""

from dataclasses import replace

from .traffic_fork import ForkTask, ForkTrial
from .traffic_fork import cases as road_cases


def cases():
    """Keep the two delayed decisions, their mirrors and four passing controls."""
    for c in road_cases():
        group, policy = c.name.rsplit("-", 1)
        if (group in {"slow-delay", "slow-mirror"} and policy in {"adaptive", "unpriced"}) or (
            group in {"early", "queue", "restart", "reserve-lead"} and policy == "main"
        ):
            yield c


class ReleaseTask(ForkTask, abstract=True):
    release = None

    def filter_command(self, ex, command, dt):
        previous = self.previous_speed
        command = super().filter_command(ex, command, dt)
        sensor = ex.perception
        if (
            command is None
            or ex.motion_holds
            or sensor.branch
            or not sensor.follow.inside
            or sensor.limit is not None
        ):
            return command
        # CARLA can gain speed for several frames after releasing the lead.
        # Estimate that residual rise before the car reaches its cruise speed.
        speed = self.previous_speed
        rise = 0.0 if previous is None else max(0.0, (speed - previous) / dt)
        bound = max(0.0, 1.44 + 2 * (2.90 - speed) - 0.40 * rise)
        self.release = dict(
            request=float(command.acceleration), speed=speed, rise=rise, bound=bound
        )
        return replace(command, acceleration=min(command.acceleration, bound))


class ReleaseTrial(ForkTrial):
    def __init__(self, case):
        super().__init__(case)
        self.task = ReleaseTask(self.skills)
        self.ex.task_runner.tasks[0] = self.task

    def tick(self, **kwargs):
        self.task.release = None
        row = super().tick(**kwargs)
        row["release_governor"] = self.task.release
        return row
