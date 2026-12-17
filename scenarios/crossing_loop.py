"""Optional probe at control rate for the single crossing fixture."""

from dataclasses import replace

from ..planning.crossing_probe import CrossingProbe
from .motion_choices import TimedTask
from .switch_challenges import WalkerFixture


class ProbeTask(TimedTask, abstract=True):
    probe = None

    def filter_command(self, executer, command, dt):
        if self.probe is None:
            return command
        return self.probe.filter(executer, command)


class LoopFixture(WalkerFixture):
    def __init__(self, spec, lane):
        super().__init__(spec, lane)
        self.task = ProbeTask(self.skills)
        self.task.ack = spec.ack
        self.ex.task_runner.tasks[0] = self.task

    def context(self, ex):
        ctx = super().context(ex)
        probe = getattr(self.task, "probe", None)
        if probe and probe.hold:
            return replace(ctx, yield_required=True)
        return ctx

    def tick(self, *, perceive=True, replan_dt=0.2):
        # Recheck immediately as a hold clears or the vehicle reaches its goal.
        if self.task.probe is not None and (
            self.task.state == "RUNNING"
            and self.task.pending.action.name == "yield"
            and not self.task.probe.hold
            and not self.context(self.ex).yield_required
            or (
                self.skills._active_route is not None
                and self.ex.ego_state.x > self.skills._active_route.path[-1][0] - 1
            )
        ):
            replan_dt = 0.05
        return super().tick(perceive=perceive, replan_dt=replan_dt)

    def enable_probe(self):
        self.task.probe = CrossingProbe()


class RetreatFixture(LoopFixture):
    """A pedestrian slows, pauses outside the lane and walks back."""

    def actors_at(self, now):
        actors = super().actors_at(min(now, self.spec.change))
        if not actors or now < self.spec.change:
            return actors
        s = self.spec
        t = now - s.change
        brake = min(t, 0.6)
        back = max(0.0, t - 1.3)
        distance = s.walk * (s.change + brake - brake**2 / 1.2)
        retreat = 0.5 * back**2 if back < 1 else back - 0.5
        speed = min(back, 1.0) if back else s.walk * (1 - brake / 0.6)
        return [
            replace(
                actors[0],
                y=s.y - distance + retreat,
                velocity=speed,
                theta=abs(actors[0].theta) if back else actors[0].theta,
            )
        ]
