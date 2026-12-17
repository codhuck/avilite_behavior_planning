"""AVLite strategies for the surveyed two-lane CARLA stress fixture."""

from dataclasses import asdict, dataclass

import numpy as np
from avlite.c10_perception.c11_perception_model import EgoState, PerceptionModel
from avlite.c10_perception.c12_perception_strategy import PerceptionStrategy
from avlite.c20_planning.c21_planning_model import LocalBehavior, LocalPlan
from avlite.c20_planning.c23_local_planning_strategy import LocalPlanningStrategy
from avlite.c30_control.c31_control_model import ControlCommandBase
from avlite.c30_control.c32_control_strategy import ControlStrategy
from avlite.c40_execution.c41_world_bridge import WorldBridge
from avlite.c50_common.c51_capabilities import StackCapability, WorldCapability
from avlite.c50_common.c52_world_sensor_datatypes import Lidar, SensorFrame

from ..execution.behavior_skills import BehaviorRoutePlanner
from ..execution.runtime import PlanningSyncExecuter
from .city_stress import DT, pedals
from .rule_behavior import route_plan


@dataclass
class PedalCommand(ControlCommandBase):
    throttle: float = 0
    brake: float = 0
    steer: float = 0


class StreetBridge(WorldBridge, abstract=True):
    world_capabilities = frozenset({WorldCapability.LIDAR_3D})
    stack_capabilities = frozenset({StackCapability.LOCALIZATION})

    def __init__(self, apply):
        super().__init__(EgoState(x=0, y=0, theta=0))
        self.apply = apply
        self.commands = 0

    def sample(self, pose, msg):
        s, d, yaw, v = pose
        self.ego_state.x, self.ego_state.y = s, -d
        self.ego_state.theta, self.ego_state.velocity = -yaw, v
        points = np.frombuffer(msg.raw_data, np.float32).reshape(-1, 4).copy()
        points[:, 1] *= -1
        mount = np.eye(4)
        mount[2, 3] = 2.1
        stamp = msg.frame * DT
        lidar = Lidar(points=points, base_to_sensor=mount, stamp=stamp)
        self.frame = SensorFrame(lidars={"roof": lidar}, primary_lidar_name="roof", stamp=stamp)

    def get_sensor_frame(self, agent_id=None):
        return self.frame

    def control_ego_state(self, cmd, dt=DT):
        if not isinstance(cmd, PedalCommand) or dt != DT:
            raise RuntimeError("Unexpected city control tick")
        self.last = {k: v for k, v in asdict(cmd).items() if k in ("steer", "brake", "throttle")}
        self.apply(**self.last)
        self.commands += 1


class ScanPerception(PerceptionStrategy, abstract=True):
    def __init__(self, pm, channel, project):
        super().__init__(pm)
        self.channel, self.project = channel, project
        self.calls = 0

    def perceive(self, perception_model=None, sensors=None):
        points = sensors.lidar.points.copy()
        points[:, 1] *= -1
        scan = self.project(points[:, :3], self.transform)
        frame = round(sensors.stamp / DT)
        perception_model.packet = self.channel.deliver(frame, scan, self.age)
        perception_model.frame_number = frame
        self.count = len(scan)
        self.calls += 1
        return perception_model


@dataclass
class StreetPlan(LocalPlan):
    """Stop intensity selected from the measured clearance on this road."""

    stop_brake: float = 0.75


class StreetPlanner(LocalPlanningStrategy, abstract=True):
    def __init__(self, route, pm, trial):
        super().__init__(route, pm)
        self.trial = trial
        self.calls = 0
        self.plan = None

    def replan(self, perception_model=None, sensors=None):
        pm = perception_model
        ego = pm.ego_vehicle
        pose = (ego.x, -ego.y, -ego.theta, ego.velocity)
        self.output, look, speed = self.trial.decide(pm.frame_number, pose, pm.packet)
        x = ego.x + look
        self.plan = StreetPlan(
            stop_brake=self.output.get("stop_brake", 0.75),
            path=[(ego.x, ego.y), (x, -self.trial.lateral(x))],
            velocity=[ego.velocity, speed],
            behavior=LocalBehavior.STOP if speed == 0 else LocalBehavior.CRUISE,
        )
        self.calls += 1
        return self.plan

    def get_local_plan(self):
        return self.plan


class StreetController(ControlStrategy, abstract=True):
    calls = 0

    def reset(self):
        self.calls = 0

    def control(self, ego, plan=None, control_dt=None, perception_model=None, sensors=None):
        x, y = plan.path[-1]
        self.calls += 1
        return PedalCommand(
            **pedals(
                x - ego.x,
                ego.y - y,
                -ego.theta,
                ego.velocity,
                plan.velocity[-1],
                stop_brake=plan.stop_brake,
            )
        )


class StreetStack:
    def __init__(self, trial, channel, project, apply):
        self.world = StreetBridge(apply)
        pm = PerceptionModel(ego_vehicle=EgoState(x=0, y=0, theta=0))
        gp = BehaviorRoutePlanner(None)
        x = np.linspace(0, 200, 401)
        gp.global_plan = route_plan(np.c_[x, np.zeros_like(x)], trial.cruise)
        self.perception = ScanPerception(pm, channel, project)
        self.planner = StreetPlanner(gp.plan(), pm, trial)
        self.controller = StreetController()
        self.ex = PlanningSyncExecuter(
            pm, self.perception, gp, self.planner, self.controller, self.world
        )
        self.ex.validate_stack()
        self.ticks = 0

    def step(self, pose, msg, age):
        self.world.sample(pose, msg)
        self.perception.age = age
        self.perception.transform = msg.transform
        self.ex.step(sim_dt=DT, pace_perception=False, pace_control=False, pace_replan=False)
        self.ticks += 1
        if any(
            n != self.ticks
            for n in (
                self.perception.calls,
                self.planner.calls,
                self.controller.calls,
                self.world.commands,
            )
        ):
            raise RuntimeError("AVLite did not run the full tick")
        return dict(**self.planner.output, **self.world.last), self.perception.count
