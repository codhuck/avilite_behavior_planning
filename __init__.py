"""AVLite planning strategies, execution tasks and compatibility exports.

AVLite discovers strategies through these imports. Existing root exports remain
available; experimental mission APIs are documented under their owning modules.
See docs/api.md before adding another root export.
"""

from .execution.adaptive_mission import (
    AdaptiveMissionTask,
    MissionSkills,
    SkillReport,
    SkillRequest,
)
from .execution.carla_task import CarlaRegulatoryTask, SensorTelemetryTask
from .execution.coordinator import (
    PlanningConfiguration,
    PlanningCoordinatorTask,
    PlanningStrategyRejected,
    PlanningStrategySelected,
    SelectPlanningStrategy,
)
from .execution.decision_status import DecisionStatusTask
from .execution.mission import ParkingMission, ParkingMissionTask
from .execution.parking_demo import ParkingDemoTrafficTask
from .execution.parking_skills import ParkingMissionSkills
from .execution.parking_task import ParkingObservation, ParkingTask
from .execution.race_traffic import RaceTrafficTask
from .execution.recovery_mission import MissionExecutionPort, RecoveryMissionTask
from .execution.runtime import (
    BehaviorPlanningPipeline,
    BehaviorStanleyController,
    PlanningBasicSim,
    PlanningSyncExecuter,
)
from .execution.switch_task import (
    PerceptionSwitchTask,
    PlannerSwitchTask,
    SelectPerceptionStack,
    SelectPlanningStack,
)
from .missions.contracts import ContractBroker, MissionOffer
from .missions.credit import DecisionRiskModel, find_last_recoverable
from .missions.evidence import CompletionModel
from .missions.grounding import MissionContract, MissionState
from .missions.policy import RecoveryDecision, RecoveryPlanner, RecoverySearchLimit
from .parking.planner import ParkingController, ParkingPlanner, ParkingRequest, ParkingType
from .parking.visibility import VisibilityParkingPlanner
from .perception.detector import SensorRegulatoryDetector
from .perception.environment import (
    CrossingOccupancy,
    EnvironmentMarker,
    EnvironmentObservation,
    ObservationCapability,
    TrafficSignal,
)
from .perception.regulatory import RegulatoryFeature, RegulatoryKind, extract_regulatory_features
from .planning.dispatcher import GlobalPlannerDispatcher, PlannerDispatcher
from .planning.global_planner import HDMapLaneFollowingPlanner
from .planning.hdmap_behavior import (
    HDMapBehaviorPlanner,
    HDMapRuleVelocityPlanner,
    HDMapStopBehaviorPlanner,
)
from .planning.race_behavior import RaceBehaviorPlanner, RacePathPlanner, RaceVelocityPlanner
from .planning.surveyed_route import SurveyedRoutePlanner
from .planning.task_model import MissionAction, MissionModel, TrainingEpisode
from .planning.task_planner import ContingentTaskPlanner, MissionDecision, PlanningBudgetExceeded
from .planning.tree_planner import HDMapBehaviorTreePlanner
from .settings import PluginSettings

__all__ = [
    "AdaptiveMissionTask",
    "BehaviorPlanningPipeline",
    "BehaviorStanleyController",
    "CarlaRegulatoryTask",
    "CompletionModel",
    "ContingentTaskPlanner",
    "ContractBroker",
    "CrossingOccupancy",
    "DecisionRiskModel",
    "DecisionStatusTask",
    "EnvironmentMarker",
    "EnvironmentObservation",
    "GlobalPlannerDispatcher",
    "HDMapBehaviorPlanner",
    "HDMapBehaviorTreePlanner",
    "HDMapLaneFollowingPlanner",
    "HDMapRuleVelocityPlanner",
    "HDMapStopBehaviorPlanner",
    "MissionAction",
    "MissionContract",
    "MissionDecision",
    "MissionExecutionPort",
    "MissionModel",
    "MissionOffer",
    "MissionSkills",
    "MissionState",
    "ObservationCapability",
    "ParkingController",
    "ParkingDemoTrafficTask",
    "ParkingMission",
    "ParkingMissionSkills",
    "ParkingMissionTask",
    "ParkingObservation",
    "ParkingPlanner",
    "ParkingRequest",
    "ParkingTask",
    "ParkingType",
    "PerceptionSwitchTask",
    "PlannerDispatcher",
    "PlannerSwitchTask",
    "PlanningBasicSim",
    "PlanningBudgetExceeded",
    "PlanningConfiguration",
    "PlanningCoordinatorTask",
    "PlanningStrategyRejected",
    "PlanningStrategySelected",
    "PlanningSyncExecuter",
    "PluginSettings",
    "RaceBehaviorPlanner",
    "RacePathPlanner",
    "RaceTrafficTask",
    "RaceVelocityPlanner",
    "RecoveryDecision",
    "RecoveryMissionTask",
    "RecoveryPlanner",
    "RecoverySearchLimit",
    "RegulatoryFeature",
    "RegulatoryKind",
    "SelectPerceptionStack",
    "SelectPlanningStack",
    "SelectPlanningStrategy",
    "SensorRegulatoryDetector",
    "SensorTelemetryTask",
    "SkillReport",
    "SkillRequest",
    "SurveyedRoutePlanner",
    "TrafficSignal",
    "TrainingEpisode",
    "VisibilityParkingPlanner",
    "extract_regulatory_features",
    "find_last_recoverable",
]
