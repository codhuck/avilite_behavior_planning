"""Finite observation models for partially observed mission execution.

Hypotheses describe persistent episode conditions. Only training records name a
hypothesis; online feedback contains an action id and an observed outcome.
"""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class MissionAction:
    name: str
    kind: str
    duration: float
    outcomes: tuple[str, ...]
    goal: str = ""
    target: str = ""
    strategy: str = ""
    requires: tuple[str, ...] = ()
    provides: tuple[str, ...] = ()
    success: str = "success"
    max_attempts: int = 1

    def __post_init__(self):
        if not self.name or self.kind not in {"execute", "inspect"}:
            raise ValueError("Action needs a name and execute/inspect kind")
        if not math.isfinite(self.duration) or self.duration <= 0:
            raise ValueError("Action duration must be finite and positive")
        if not self.outcomes or len(set(self.outcomes)) != len(self.outcomes):
            raise ValueError("Action outcomes must be nonempty and unique")
        if any(not isinstance(label, str) or not label for label in self.outcomes):
            raise ValueError("Outcome labels must be nonempty strings")
        if type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        if self.kind == "execute" and (not self.goal or self.success not in self.outcomes):
            raise ValueError("Execution needs a goal and a success outcome")
        if self.kind == "inspect" and self.goal:
            raise ValueError("An inspection cannot complete a mission goal")
        if len(set(self.requires)) != len(self.requires) or self.goal in self.requires:
            raise ValueError("Invalid action prerequisites")
        if self.kind == "inspect" and self.provides:
            raise ValueError("Inspections update beliefs, not completed task facts")
        if any(not isinstance(f, str) or not f for f in (*self.requires, *self.provides)):
            raise ValueError("Task facts must be named")


@dataclass(frozen=True)
class TrainingEpisode:
    hypothesis: str
    observations: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class MissionModel:
    hypotheses: tuple[str, ...]
    prior: tuple[float, ...]
    actions: tuple[MissionAction, ...]
    # action -> hypothesis -> outcome probability, aligned with action.outcomes
    likelihoods: tuple[tuple[tuple[float, ...], ...], ...]

    def __post_init__(self):
        if not self.hypotheses or len(set(self.hypotheses)) != len(self.hypotheses):
            raise ValueError("Hypotheses must be nonempty and unique")
        if any(not isinstance(h, str) or not h for h in self.hypotheses):
            raise ValueError("Hypotheses must have nonempty names")
        self._distribution(self.prior, len(self.hypotheses))
        if not self.actions or len({a.name for a in self.actions}) != len(self.actions):
            raise ValueError("Actions must be nonempty and unique")
        if len(self.likelihoods) != len(self.actions):
            raise ValueError("Missing action likelihoods")
        for action, rows in zip(self.actions, self.likelihoods):
            if len(rows) != len(self.hypotheses):
                raise ValueError("Missing hypothesis likelihoods")
            for row in rows:
                self._distribution(row, len(action.outcomes))

    @staticmethod
    def _distribution(values, size):
        if (
            len(values) != size
            or any(not math.isfinite(p) or p < 0 for p in values)
            or not math.isclose(sum(values), 1.0, abs_tol=1e-9)
        ):
            raise ValueError("Expected a finite normalized probability distribution")

    def index(self, action):
        return [a.name for a in self.actions].index(action)

    def observe(self, belief, action, outcome):
        """Bayes update. Impossible evidence is rejected rather than ignored."""
        self._distribution(belief, len(self.hypotheses))
        i = self.index(action)
        j = self.actions[i].outcomes.index(outcome)
        weights = tuple(p * row[j] for p, row in zip(belief, self.likelihoods[i]))
        mass = sum(weights)
        if mass <= 0:
            raise ValueError("Observation is outside the model support")
        return mass, tuple(w / mass for w in weights)

    @classmethod
    def fit(cls, hypotheses, actions, episodes, smoothing=0.5):
        """Fit categorical likelihoods with Dirichlet smoothing.

        Count the prior once per episode, not once per observation. Require data
        for every action/condition pair so missing coverage cannot look learned.
        """
        hypotheses, actions = tuple(hypotheses), tuple(actions)
        if not math.isfinite(smoothing) or smoothing <= 0:
            raise ValueError("Smoothing must be positive and finite")
        counts = [[[smoothing] * len(a.outcomes) for _ in hypotheses] for a in actions]
        coverage = [[0] * len(hypotheses) for _ in actions]
        prior = [smoothing] * len(hypotheses)
        names = [a.name for a in actions]
        for episode in episodes:
            h = hypotheses.index(episode.hypothesis)
            prior[h] += 1
            for name, outcome in episode.observations:
                i = names.index(name)
                j = actions[i].outcomes.index(outcome)
                counts[i][h][j] += 1
                coverage[i][h] += 1
        if any(n == 0 for row in coverage for n in row):
            raise ValueError("Training must cover every action/hypothesis pair")
        normalized = tuple(
            tuple(tuple(n / sum(row) for n in row) for row in table) for table in counts
        )
        return cls(hypotheses, tuple(n / sum(prior) for n in prior), actions, normalized)

    def save(self, path):
        Path(path).write_text(json.dumps({"version": 1, **asdict(self)}, indent=2) + "\n")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if data.pop("version", None) != 1:
            raise ValueError("Unsupported mission model version")
        actions = []
        for item in data.pop("actions"):
            actions.append(
                MissionAction(
                    **{
                        **item,
                        "outcomes": tuple(item["outcomes"]),
                        "requires": tuple(item.get("requires", ())),
                        "provides": tuple(item.get("provides", ())),
                    },
                )
            )
        return cls(
            actions=tuple(actions),
            hypotheses=tuple(data.pop("hypotheses")),
            prior=tuple(data.pop("prior")),
            likelihoods=tuple(
                tuple(tuple(row) for row in table) for table in data.pop("likelihoods")
            ),
            **data,
        )
