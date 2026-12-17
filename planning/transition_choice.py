"""Paired preference learning for requests. Motion permission belongs to the tree."""

from __future__ import annotations

import numpy as np

from .behavior_policy import BehaviorAction, BehaviorDecision, RuleBehaviorPolicy
from .behavior_tree import Action, Condition, Selector, Sequence, Status, Tick
from .transfer_ranker import SCENE, STATUS, _fit_head, utility

MOTION = (
    "speed",
    "age",
    "bus_gap",
    "traffic_gap",
    "closing",
    "pedestrian",
    "cross_y",
    "cross_speed",
    "remaining",
)
HANDOVER = ("ready", "follow", "active_age", "queue", "ack")


def vector(obs, domain, mode):
    if domain not in ("motion", "bay_exit", "crosswalk") or mode not in (
        "scene",
        "direct",
        "paired",
    ):
        raise ValueError("Invalid model type")
    if domain == "crosswalk":
        keys = ("speed", "age", "distance", "cross_y", "cross_speed", "remaining")
        x = [float(obs[k]) for k in keys]
        if mode != "scene":
            x.extend([obs["ack"], obs["ack"] * obs["cross_speed"]])
        if not np.isfinite(x).all() or min(x) < 0 or obs["remaining"] <= 0:
            raise ValueError("Invalid crossing observation")
        return x
    moving = domain == "motion"
    keys = MOTION if moving else SCENE
    if mode != "scene":
        keys += HANDOVER if moving else STATUS
    x = [float(obs[k]) for k in keys]
    if min(obs["age"], obs["speed"]) < 0 or obs["remaining"] <= 0:
        raise ValueError("Invalid observation")
    if mode != "scene":
        if obs["ready"] not in (0, 1):
            raise ValueError("Invalid readiness")
        if moving:
            if min(obs["queue"], obs["ack"]) < 0:
                raise ValueError("Invalid service time")
            # Preparation can overlap braking and a stopped cancellation.
            stopped = obs["speed"] / 3 + obs["ack"]
            handover = max(stopped, obs["queue"])
            gap = obs["traffic_gap"] / max(0.5, obs["closing"])
            x.extend(
                (
                    handover,
                    obs["remaining"] - handover,
                    gap - handover,
                    obs["pedestrian"] * handover,
                )
            )
        else:
            x.extend(
                (
                    obs["exit"] * obs["ready"],
                    obs["visible"] * obs["exit"],
                    obs["exit"] * max(0, -obs["x"]) / max(0.5, obs["speed"]),
                )
            )
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite observation")
    return x


def fit(rows, domain, mode, penalty):
    if not rows or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Missing observations or bad regularization")
    intents = ("early", "reactive") if domain == "crosswalk" else ("wait", "prepare")
    x, y = [], []
    for r in rows:
        wait, prepare = r["outcomes"]
        if (
            not r["valid"]
            or wait["features"] != prepare["features"]
            or (wait["intent"], prepare["intent"]) != intents
        ):
            raise ValueError("Unmatched training data")
        x.append(vector(wait["features"], domain, mode))
        y.append([utility(wait), utility(prepare)])
    x = np.array(x)
    y = np.array(y)
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-5] = 1
    design = np.c_[np.ones(len(x)), (x - mean) / scale]
    if mode == "direct":
        weights = _fit_head(design, y, penalty)
    else:
        # A tie supplies no direction. Keep every pair (including ties) for scoring.
        diff = y[:, 1] - y[:, 0]
        keep = np.abs(diff) > 1.0e-3
        if not keep.any():
            raise ValueError("No informative action pairs")
        weights = _fit_head(design[keep], diff[keep] > 0, penalty, True)
    return dict(
        domain=domain,
        mode=mode,
        penalty=penalty,
        mean=mean.tolist(),
        scale=scale.tolist(),
        weights=weights,
    )


def margin(model, obs):
    x = np.array(vector(obs, model["domain"], model["mode"]))
    score = np.r_[1.0, (x - model["mean"]) / model["scale"]] @ model["weights"]
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite estimate")
    if "band" in model and abs(score) <= model["band"]:
        return 1.0 if obs["ready"] else -1.0
    return float(score[1] - score[0] if model["mode"] == "direct" else score)


class TransitionTree:
    """Latch the planning request once. Keep live rule checks above any request."""

    def __init__(self, model):
        self.model = model
        self.intent = None
        self.score = None
        self.baseline = RuleBehaviorPolicy()
        self.tree = Selector(
            "Transition",
            [
                Sequence(
                    "RulePriority",
                    [
                        Condition("Protected", lambda t: t.values["protected"]),
                        Action("PreserveRule", lambda t: Status.SUCCESS),
                    ],
                ),
                Sequence(
                    "Anticipate",
                    [
                        Condition(
                            "EarlyYield",
                            lambda t: (
                                self.intent == "early"
                                and t.values["approaching"]
                                and t.values["can_yield"]
                            ),
                        ),
                        Action("YieldBeforeCrossing", self._yield),
                    ],
                ),
                Sequence(
                    "Hold",
                    [
                        Condition(
                            "WaitRequested", lambda t: self.intent == "wait" and t.values["blocked"]
                        ),
                        Action("WaitForRelease", self._wait),
                    ],
                ),
                Action("RecheckPreparedSkill", lambda t: Status.SUCCESS),
            ],
        )

    def request(self, obs):
        if self.intent is not None:
            raise RuntimeError("A decision is already active")
        self.score = margin(self.model, obs)
        if self.model["domain"] == "crosswalk":
            self.intent = "reactive" if self.score > 0 else "early"
        else:
            self.intent = "prepare" if self.score > 0 else "wait"
        return self.intent

    @staticmethod
    def _yield(t):
        t.values["decision"] = BehaviorDecision(BehaviorAction.YIELD, "anticipatory_yield")
        return Status.SUCCESS

    @staticmethod
    def _wait(t):
        t.values["decision"] = BehaviorDecision(BehaviorAction.WAIT, "wait_for_bus")
        return Status.SUCCESS

    def choose(self, context, assessments, committed=None):
        decision, trace = self.baseline.choose(context, assessments, committed)
        protected = (
            not context.fresh()
            or context.yield_required
            or context.parking_requested
            or committed is not None
        )
        yielding = assessments.get(BehaviorAction.YIELD)
        tick = Tick(
            dict(
                decision=decision,
                protected=protected,
                blocked=context.blocked,
                approaching=getattr(context, "approaching", False) and not context.blocked,
                can_yield=yielding and yielding.allowed,
            )
        )
        self.tree.tick(tick)
        return tick.values["decision"], trace + tick.trace
