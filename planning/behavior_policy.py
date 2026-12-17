"""Rule baseline over observed conditions and explicit skill assessments."""

import math
from dataclasses import dataclass
from enum import Enum

from .behavior_tree import Action, Condition, Selector, Sequence, Status, Tick


class BehaviorAction(str, Enum):
    FOLLOW = "follow"
    WAIT = "wait"
    YIELD = "yield"
    BYPASS = "bypass"
    PARK = "park"


@dataclass(frozen=True)
class BehaviorContext:
    stamp: float
    observed_at: float
    healthy: bool
    blocked: bool = False
    yield_required: bool = False
    parking_requested: bool = False

    def fresh(self, maximum_age: float = 0.3) -> bool:
        return (
            self.healthy
            and math.isfinite(self.stamp)
            and math.isfinite(self.observed_at)
            and 0 <= self.stamp - self.observed_at <= maximum_age
        )


@dataclass(frozen=True)
class ActionAssessment:
    """Ready describes the adapter; feasible describes its current proposal."""

    ready: bool
    feasible: bool
    reason: str

    @property
    def allowed(self) -> bool:
        return self.ready and self.feasible


@dataclass(frozen=True)
class BehaviorDecision:
    action: BehaviorAction
    reason: str


class RuleBehaviorPolicy:
    """Reactive priorities; keep a feasible committed maneuver until completion."""

    def __init__(self) -> None:
        def choose(action, reason):
            def select(tick):
                tick.values["decision"] = BehaviorDecision(action, reason)
                return Status.SUCCESS

            return Action(reason, select)

        def branch(name, condition, action, reason):
            return Sequence(name, [Condition(name, condition), choose(action, reason)])

        self.tree = Selector(
            "Behavior",
            [
                branch(
                    "Freshness",
                    lambda t: not t.values["context"].fresh(),
                    BehaviorAction.WAIT,
                    "observation_unavailable",
                ),
                branch(
                    "Yield",
                    lambda t: t.values["context"].yield_required,
                    BehaviorAction.YIELD,
                    "right_of_way",
                ),
                Sequence(
                    "Continue",
                    [
                        Condition("HasCommitment", lambda t: t.values["committed"] is not None),
                        Action("ContinueCommitted", self._continue),
                    ],
                ),
                branch(
                    "Parking",
                    lambda t: t.values["context"].parking_requested,
                    BehaviorAction.PARK,
                    "parking_requested",
                ),
                branch(
                    "Obstacle",
                    lambda t: t.values["context"].blocked,
                    BehaviorAction.BYPASS,
                    "route_blocked",
                ),
                choose(BehaviorAction.FOLLOW, "route_clear"),
            ],
        )

    @staticmethod
    def _continue(tick: Tick) -> Status:
        tick.values["decision"] = BehaviorDecision(tick.values["committed"], "continue_maneuver")
        return Status.SUCCESS

    def choose(
        self,
        context: BehaviorContext,
        assessments: dict[BehaviorAction, ActionAssessment],
        committed: BehaviorAction | None = None,
    ) -> tuple[BehaviorDecision, list]:
        tick = Tick(dict(context=context, committed=committed))
        self.tree.tick(tick)
        decision = tick.values["decision"]
        assessment = assessments.get(decision.action)
        follow = assessments.get(BehaviorAction.FOLLOW)
        if (
            committed == BehaviorAction.BYPASS
            and decision.action == BehaviorAction.BYPASS
            and not context.blocked
            and not context.parking_requested
            and follow
            and follow.allowed
            and follow.reason == "resume_follow"
        ):
            return BehaviorDecision(BehaviorAction.FOLLOW, "resume_after_interruption"), tick.trace
        if (
            follow
            and follow.allowed
            and follow.reason == "approach_clear"
            and decision.action in {BehaviorAction.BYPASS, BehaviorAction.FOLLOW}
            and committed is None
        ):
            return BehaviorDecision(BehaviorAction.FOLLOW, "approach_refuge"), tick.trace
        if assessment is None or not assessment.allowed:
            reason = "unregistered_skill" if assessment is None else assessment.reason
            decision = BehaviorDecision(BehaviorAction.WAIT, reason)
            if (
                context.fresh()
                and not context.yield_required
                and not context.parking_requested
                and committed == BehaviorAction.BYPASS
                and follow is not None
                and follow.allowed
                and follow.reason == "rejoin_clear"
            ):
                decision = BehaviorDecision(BehaviorAction.FOLLOW, "return_to_route")
        return decision, tick.trace
