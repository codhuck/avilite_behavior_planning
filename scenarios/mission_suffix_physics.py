"""Physical skill adapter for sequence mission planning on the surveyed shuttle pad."""

import math
from dataclasses import replace

import numpy as np

from ..execution.adaptive_mission import AdaptiveMissionTask, MissionSkills, SkillReport
from ..missions.grounding import route_operations
from ..planning.mission_diffusion import DiffusionMissionPlanner
from ..planning.mission_recourse import fit_shared_outcomes
from ..planning.task_model import MissionAction
from .mission_physics import ShuttleSimulation


def physical_actions():
    return (
        MissionAction("inspect_gate", "inspect", 1, ("free", "occupied"), target="G"),
        MissionAction("inspect_drop", "inspect", 1, ("free", "occupied"), target="B"),
        MissionAction(
            "inspect_park", "inspect", 1, ("free", "occupied"), target="N", requires=("near",)
        ),
        MissionAction(
            "drop_B",
            "execute",
            50,
            ("success", "failure"),
            goal="dropoff",
            target="B",
            provides=("near",),
        ),
        MissionAction(
            "drop_C",
            "execute",
            60,
            ("success", "failure"),
            goal="dropoff",
            target="C",
            provides=("far",),
        ),
        MissionAction(
            "wait_drop_B",
            "execute",
            70,
            ("success", "failure"),
            goal="dropoff",
            target="B",
            provides=("near",),
        ),
        MissionAction(
            "wait_drop_C",
            "execute",
            80,
            ("success", "failure"),
            goal="dropoff",
            target="C",
            provides=("far",),
        ),
        MissionAction(
            "park_N",
            "execute",
            40,
            ("success", "failure"),
            goal="park",
            target="N",
            requires=("dropoff", "near"),
        ),
        MissionAction(
            "park_F",
            "execute",
            65,
            ("success", "failure"),
            goal="park",
            target="F",
            requires=("dropoff",),
        ),
    )


def fit_physical_model(batches):
    """Read only matched observed physical branch results, not world schedules."""
    rows = []
    seen = set()
    for batch in batches:
        if batch["checkpoint"] in seen or batch["backend"] != "avlite_basicsim_physics":
            raise ValueError("Duplicate or nonphysical training checkpoint")
        seen.add(batch["checkpoint"])
        branches = batch["branches"]
        if any(
            b["checkpoint"] != batch["checkpoint"] or b["collisions"] or b["boundary_violations"]
            for b in branches.values()
        ):
            raise ValueError("Invalid matched branch collection")
        row = [-1] * 9
        for branch in (b for k, b in branches.items() if k.endswith(":early")):
            for event in branch["events"]:
                if event["event"] == "inspection" and len(event["resources"]) == 1:
                    resource = event["resources"][0]
                    if resource in ("G", "B", "N") and event["result"] in ("free", "occupied"):
                        i = ("G", "B", "N").index(resource)
                        code = int(event["result"] == "occupied")
                        if row[i] != -1 and row[i] != code:
                            raise ValueError("Observation changes across matched early branches")
                        row[i] = code
        for i, (drop, period) in enumerate(
            (("B", "early"), ("C", "early"), ("B", "late"), ("C", "late")), 3
        ):
            row[i] = int(not batch["outcomes"][f"drop:{drop}:{period}"])
        for k, branch in branches.items():
            if not k.endswith(":early") or branch["drop"] is None:
                continue
            park = k.split(":")[1]
            i = 7 if park == "N" else 8
            code = int(not branch["success"])
            if row[i] != -1 and row[i] != code:
                raise ValueError("Parking outcome differs across early branches")
            row[i] = code
        rows.append(row)
    model, history = fit_shared_outcomes(
        physical_actions(), np.asarray(rows), components=4, seed=811
    )
    return model, dict(
        rows=rows,
        maps=sorted({b["map"] for b in batches}),
        checkpoints=sorted(seen),
        training_log_likelihood=history[-1],
    )


class ShuttleSequenceSkills(MissionSkills):
    """Dispatch one physically verified service at a time, under executor ownership."""

    def __init__(self, simulation):
        self.sim = simulation
        self.pending = None

    def start(self, executer, request):
        if self.pending is not None or abs(executer.world.get_ego_state().velocity) > 0.02:
            raise ValueError("Skill handover requires standstill and no pending request")
        self.pending = request.request_id
        action = request.action
        if action.kind == "inspect":
            executer.hold_motion(self.sim.task, "mission_observation")
            return
        wait = 20 if action.name.startswith("wait_") else 0
        if action.goal == "dropoff":
            if self.sim.drop is not None:
                raise ValueError("Verified drop-off cannot be undone")
            operations = route_operations(self.sim.layout, None, action.target, "F", wait)
            end = next(i for i, op in enumerate(operations) if op == ("service", action.target))
            operations = operations[: end + 1]
        else:
            if self.sim.drop is None:
                raise ValueError("Drop-off must complete before parking")
            operations = route_operations(
                self.sim.layout, self.sim.drop, self.sim.drop, action.target
            )
        self.sim.task.launch(executer, operations, request.deadline)

    def poll(self, executer, request):
        if request.request_id != self.pending:
            return None
        if request.action.kind == "inspect":
            if executer.elapsed_sim_time < request.started_at + 0.5:
                return None
            result = self.sim.observe((request.action.target,))
            if result == "unknown":
                raise RuntimeError("Inspection unavailable; no free-space assumption")
            return SkillReport(request.request_id, result)
        if self.sim.task.status == "RUNNING" or abs(executer.world.get_ego_state().velocity) > 0.02:
            return None
        if self.sim.task.status == "COMPLETE":
            actual = self.sim.drop if request.action.goal == "dropoff" else self.sim.park
            if actual != request.action.target:
                raise RuntimeError("Missing physical postcondition")
            outcome = "success"
        elif self.sim.task.failure in {"unavailable", "observed_path_obstruction"} or str(
            self.sim.task.failure
        ).startswith("unreachable:"):
            outcome = "failure"
        else:
            raise RuntimeError("Physical skill failure: " + str(self.sim.task.failure))
        return SkillReport(request.request_id, outcome)

    def cancel(self, executer, request):
        if request.request_id != self.pending:
            raise ValueError("Wrong physical skill request")
        self.sim.task.finish(executer, "CANCELLED", "mission_skill_released")
        self.pending = None


class VisibleMissionPlanner(DiffusionMissionPlanner):
    """Exclude inspections outside the declared sensing range using public pose."""

    def __init__(self, simulation, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sim = simulation

    def choose(self, *args, **kwargs):
        ego = self.sim.ex.world.get_ego_state()
        unavailable = tuple(
            i
            for i, action in enumerate(self.model.actions)
            if action.kind == "inspect"
            and math.hypot(
                self.sim.layout.region(action.target).centroid.x - ego.x,
                self.sim.layout.region(action.target).centroid.y - ego.y,
            )
            > 45
        )
        return super().choose(*args, unavailable=unavailable, **kwargs)


def run_physical(episode, model, actor, *, proposal="diffusion", budget=180, samples=16):
    with ShuttleSimulation(episode) as sim:
        checkpoint = sim.checkpoint()
        # Conservative time scaling is declared; the neural actor was trained on
        # task-level data. These runs test integration, not learned physical timing.
        model = replace(
            model,
            actions=tuple(
                replace(a, duration=a.duration * max(1, episode.layout.stretch))
                for a in model.actions
            ),
        )
        planner = VisibleMissionPlanner(
            sim,
            model,
            ("dropoff", "park"),
            actor,
            proposal=proposal,
            samples=samples,
            seed=episode.seed,
            planning_budget_ms=500,
        )
        task = AdaptiveMissionTask()
        task.configure(
            sim.ex, planner, ShuttleSequenceSkills(sim), sim.ex.elapsed_sim_time + budget
        )
        sim.ex.task_runner.tasks.append(task)
        for _ in range(math.ceil(budget / 0.1) + 2):
            sim.tick()
            if task.state in {"COMPLETE", "BLOCKED", "CANCELLED"}:
                break
        if task.pending:
            task.cancel(sim.ex, "study_finished")
        return dict(
            checkpoint=checkpoint,
            map=episode.layout.name,
            seed=episode.seed,
            state=task.state,
            reason=task.reason,
            success=task.state == "COMPLETE",
            drop=sim.drop,
            park=sim.park,
            elapsed=sim.ex.elapsed_sim_time - sim.checkpoint_time,
            collisions=sim.collisions,
            boundary_violations=sim.boundary_violations,
            history=task.history,
            planning=planner.audit,
            telemetry=sim.trace,
            skill_events=sim.task.events,
            physics="AVLite PlanningBasicSim",
        )
