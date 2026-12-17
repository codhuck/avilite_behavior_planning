"""Optional rear-traffic forecast applied to both departure requests."""

from ..planning.behavior_policy import ActionAssessment, BehaviorAction
from ..planning.exit_gap import ExitGap
from .behavior_transfer import EntrySkills, TransferFixture


class GuardedEntrySkills(EntrySkills):
    gate = None
    last_reason = "clear"

    def assess(self, ex, action, context):
        if action == BehaviorAction.FOLLOW and self.exit_lane and not self.launched:
            if context.fresh():
                self.last_reason = self.gate.assess(
                    ex.pm.ego_vehicle, ex.pm.agent_vehicles, context.stamp - context.observed_at
                )
            else:
                self.last_reason = "observation_unavailable"
            if self.last_reason != "clear":
                return ActionAssessment(True, False, self.last_reason)
        return super().assess(ex, action, context)


class GuardedTransferFixture(TransferFixture):
    def make_skills(self, intent):
        if not self.exit:
            return super().make_skills(intent)
        route = self.paths[intent]
        skills = GuardedEntrySkills(
            {BehaviorAction.FOLLOW: route},
            self.area,
            self.context,
            road_rules=False,
            timed_clearance=True,
            cancellation_clearance=True,
            smooth_cancellation=True,
        )
        skills.gate = ExitGap(
            self.road,
            route.path[-1],
            skills.lines[BehaviorAction.FOLLOW].length,
            max(route.velocity),
        )
        return skills

    def checkpoint(self):
        data = super().checkpoint()
        if self.exit:
            data["unpassed"] = sorted(self.skills.gate.unpassed)
        return data
