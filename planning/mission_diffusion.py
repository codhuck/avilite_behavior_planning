"""Categorical diffusion proposals for causal, observation-conditioned task repair.

Inference uses NumPy; PyTorch is needed only by the separate training command.
The network proposes priority suffixes. A finite outcome-tree evaluator ranks
observable recourse, independently of the proposal family and motion controller.
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .discrete_diffusion import probabilities, reverse_posterior, sample_categorical, schedule
from .mission_recourse import RecourseEvaluator
from .task_planner import ContingentTaskPlanner, MissionDecision


def context_features(model, goals, belief, done, used, remaining):
    """Public task graph and posterior moments; no hidden episode label or schedule."""
    model._distribution(belief, len(model.prior))
    done, goals = frozenset(done), frozenset(goals)
    enabled = set(RecourseEvaluator(model, goals).enabled(done, used, remaining))
    p = np.asarray([np.asarray(table)[:, 0] for table in model.likelihoods])
    mean = p @ np.asarray(belief)
    covariance = (p * np.asarray(belief)) @ p.T - np.outer(mean, mean)
    rows, dependencies = [], []
    for i, a in enumerate(model.actions):
        dist = np.asarray(belief) @ np.asarray(model.likelihoods[i])
        rows.append(
            [
                a.duration / max(remaining, 0.1),
                dist[a.outcomes.index(a.success)] if a.goal else dist[0],
                -float(np.sum(dist * np.log(np.maximum(dist, 1e-12)))),
                used[i] / a.max_attempts,
                float(bool(a.goal) and a.goal in done),
                float(i in enabled),
                float(a.goal in goals),
                float(a.kind == "inspect"),
            ]
        )
        dependencies.append(
            [float(bool(set(a.requires) & {b.goal, *b.provides})) for b in model.actions]
        )
    return np.concatenate(
        [
            np.asarray(rows).ravel(),
            covariance.ravel(),
            np.asarray(dependencies).ravel(),
            [remaining / 20, len(goals - done) / max(1, len(goals))],
        ]
    ).astype(np.float32)


class MissionSequenceModel:
    """Small conditional sequence denoiser or matched autoregressive proposal."""

    def __init__(self, weights, metadata):
        self.metadata, self.weights = dict(metadata), dict(weights)
        self.n, self.steps = int(metadata["actions"]), int(metadata["steps"])
        if metadata.get("schema") != 1 or metadata.get("kind") not in {"diffusion", "ar"}:
            raise ValueError("Unsupported mission sequence checkpoint")
        if not 2 <= self.n <= 32:
            raise ValueError("Unsupported action count")
        self.cumulative, self.beta = schedule(self.steps)
        width, context = int(metadata["width"]), self.n * 8 + 2 * self.n**2 + 2
        shapes = {
            "w1": (context + self.n**2 + 4, width),
            "b1": (width,),
            "w2": (width, width),
            "b2": (width,),
            "w3": (width, self.n**2),
            "b3": (self.n**2,),
            "center": (context,),
            "scale": (context,),
        }
        if set(weights) != set(shapes):
            raise ValueError("Invalid checkpoint tensors")
        for name, shape in shapes.items():
            value = np.asarray(weights[name], dtype=np.float32)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError("Invalid checkpoint tensor " + name)
            self.weights[name] = value
        if np.any(self.weights["scale"] <= 0):
            raise ValueError("Invalid normalization")

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.stat().st_size > 8_000_000:
            raise ValueError("Checkpoint too large")
        with np.load(path, allow_pickle=False) as f:
            result = cls(
                {k: f[k] for k in f.files if k != "metadata"}, json.loads(str(f["metadata"]))
            )
        result.digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return result

    def logits(self, context, tokens, t):
        tokens = np.asarray(tokens, dtype=int)
        batch = len(tokens)
        onehot = np.eye(self.n, dtype=np.float32)[np.maximum(tokens, 0)]
        onehot[tokens < 0] = 0
        tt = np.broadcast_to(t, (batch,))[:, None]
        timing = np.concatenate([tt, tt**2, np.sin(np.pi * tt), np.cos(np.pi * tt)], axis=1)
        w = self.weights
        c = (np.asarray(context) - w["center"]) / w["scale"]
        c = np.broadcast_to(c, (batch, len(w["center"])))
        x = np.concatenate([c, onehot.reshape(batch, -1), timing], axis=1)
        h = np.tanh(x @ w["w1"] + w["b1"])
        h = np.tanh(h @ w["w2"] + w["b2"])
        return (h @ w["w3"] + w["b3"]).reshape(batch, self.n, self.n)

    def sample(self, context, *, count=16, prefix=(), seed=0):
        if not 1 <= count <= 256 or len(prefix) > self.n or len(set(prefix)) != len(prefix):
            raise ValueError("Invalid sample count or frozen prefix")
        if any(type(i) is not int or not 0 <= i < self.n for i in prefix):
            raise ValueError("Invalid prefix token")
        if (
            np.asarray(context).shape != self.weights["center"].shape
            or not np.isfinite(context).all()
        ):
            raise ValueError("Invalid mission context")
        rng = np.random.default_rng(seed)
        remaining = [i for i in range(self.n) if i not in prefix]
        tokens = np.full((count, self.n), -1, dtype=int)
        tokens[:, : len(prefix)] = prefix
        if not remaining:
            return tokens, dict(reverse_steps=[], projected=0, frozen_prefix=list(prefix))
        mask = np.zeros((count, self.n), dtype=bool)
        mask[:, remaining] = True
        if self.metadata["kind"] == "ar":
            for position in range(len(prefix), self.n):
                logits = self.logits(context, tokens, position / self.n)[:, position]
                chosen = sample_categorical(probabilities(logits, mask), rng)
                tokens[:, position] = chosen
                mask[np.arange(count), chosen] = False
            return tokens, dict(reverse_steps=[], projected=0, frozen_prefix=list(prefix))
        tokens[:, len(prefix) :] = rng.choice(remaining, (count, len(remaining)))
        flat_mask = np.tile(mask[:, None, :], (1, len(remaining), 1)).reshape(-1, self.n)
        for t in range(self.steps, 0, -1):
            logits = self.logits(context, tokens, t / self.steps)[:, len(prefix) :]
            clean = probabilities(logits.reshape(-1, self.n), flat_mask)
            posterior = reverse_posterior(
                clean,
                tokens[:, len(prefix) :].reshape(-1),
                flat_mask,
                self.cumulative[t - 1],
                self.cumulative[t],
                self.beta[t - 1],
            )
            tokens[:, len(prefix) :] = sample_categorical(posterior, rng).reshape(count, -1)
        # Product corruption allows duplicate noisy tokens. Project final clean
        # distributions to a bijection, with Gumbel perturbations for diversity.
        # This is explicit constrained decoding, not the exact permutation posterior.
        projected = 0
        score = np.log(np.maximum(clean.reshape(count, len(remaining), self.n), 1e-12))
        for row in range(count):
            if len(set(tokens[row])) == self.n:
                continue
            costs = -(score[row][:, remaining] + rng.gumbel(size=(len(remaining), len(remaining))))
            positions, columns = linear_sum_assignment(costs)
            tokens[row, len(prefix) + positions] = np.asarray(remaining)[columns]
            projected += 1
        return tokens, dict(
            reverse_steps=list(range(self.steps, 0, -1)),
            projected=projected,
            frozen_prefix=list(prefix),
        )


class DiffusionMissionPlanner(ContingentTaskPlanner):
    """Drop-in planner for AdaptiveMissionTask; repair only after verified reports.

    All proposal families share the same evaluator and explicit candidate budget.
    Inference/execution time are reported separately: this is not a hard real-time
    guarantee. No hidden state, simulator object or future report is accepted.
    """

    def __init__(
        self,
        model,
        goals,
        actor=None,
        *,
        proposal="diffusion",
        samples=16,
        recourse=True,
        repair=True,
        retain=True,
        seed=0,
        max_states=100000,
        planning_budget_ms=250.0,
    ):
        super().__init__(model, goals, max_states=max_states)
        if proposal not in {"diffusion", "ar", "random", "beam", "fixed"}:
            raise ValueError("Unknown proposal family")
        if not 1 <= samples <= 256 or any(a.max_attempts != 1 for a in model.actions):
            raise ValueError("Sequence planner supports one attempt per named action")
        if proposal in {"diffusion", "ar"} and (
            actor is None or actor.n != len(model.actions) or actor.metadata["kind"] != proposal
        ):
            raise ValueError("Matching trained sequence model required")
        if not np.isfinite(planning_budget_ms) or planning_budget_ms <= 0:
            raise ValueError("Planning time budget must be positive")
        self.planning_budget_ms = planning_budget_ms
        self.actor, self.proposal, self.samples = actor, proposal, samples
        self.recourse, self.repair, self.seed = bool(recourse), bool(repair), seed
        self.audit, self.executed, self.last_order = [], [], None
        self.retain, self.recourse_tails = bool(retain), ()
        self.previous_attempts = (0,) * len(model.actions)

    def _orders(self, belief, done, used, remaining):
        n = len(self.model.actions)
        prefix = tuple(self.executed)
        suffix = [i for i in range(n) if i not in prefix]
        if self.proposal in {"diffusion", "ar"}:
            return self.actor.sample(
                context_features(self.model, self.goals, belief, done, used, remaining),
                count=self.samples,
                prefix=prefix,
                seed=self.seed + len(self.audit) * 1009,
            )
        rng = np.random.default_rng(self.seed + len(self.audit) * 1009)
        if self.proposal == "beam":
            # Deterministic beam over action permutations, scored by expected
            # immediately achievable goals and cost. Full recourse is common below.
            beam = [((), 0.0)]
            for _ in suffix:
                expanded = []
                for seq, score in beam:
                    for i in suffix:
                        if i in seq:
                            continue
                        a = self.model.actions[i]
                        p = float(np.dot(belief, np.asarray(self.model.likelihoods[i])[:, 0]))
                        known = set(done) | {
                            f
                            for k in seq
                            for f in (self.model.actions[k].goal, *self.model.actions[k].provides)
                        }
                        increment = (p if a.goal else 0.1) / a.duration
                        increment -= 2 * len(set(a.requires) - known)
                        expanded.append(((*seq, i), score + increment / (len(seq) + 1)))
                beam = sorted(expanded, key=lambda item: (-item[1], item[0]))[: self.samples]
            orders = [(*prefix, *seq) for seq, _ in beam]
        elif self.proposal == "fixed":
            suffix.sort(
                key=lambda i: (self.model.actions[i].kind == "inspect", self.model.actions[i].name)
            )
            orders = [(*prefix, *suffix)]
        else:
            orders = [(*prefix, *rng.permutation(suffix)) for _ in range(self.samples)]
        return np.asarray(orders, dtype=int), dict(frozen_prefix=list(prefix))

    def choose(self, belief=None, *, completed=(), attempts=None, remaining, unavailable=()):
        started = time.perf_counter()
        model = self.model
        belief = tuple(model.prior if belief is None else belief)
        used = tuple((0,) * len(model.actions) if attempts is None else attempts)
        done = frozenset(completed)
        evaluator = RecourseEvaluator(
            model,
            self.goals,
            max_states=self.max_states,
            deadline=started + self.planning_budget_ms / 1000,
            unavailable=unavailable,
        )
        evaluator.validate([tuple(range(len(model.actions)))], belief, done, used, remaining)
        if any(a < b for a, b in zip(used, self.previous_attempts)):
            raise ValueError("Create a new planner after resetting a mission")
        new = [i for i, (a, b) in enumerate(zip(used, self.previous_attempts)) if a > b]
        self.executed.extend(i for i in new if i not in self.executed)
        self.previous_attempts = used
        if self.goals <= done:
            return MissionDecision(None, 1, 0, 0, "complete")
        if self.last_order is not None and not self.repair:
            orders, info = np.asarray([self.last_order]), dict(reused=True)
        else:
            orders, info = self._orders(belief, done, used, remaining)
        orders = tuple(dict.fromkeys(tuple(int(i) for i in o) for o in orders))
        retained_floor, retained_evaluations = None, 0
        if self.retain and self.repair and self.recourse_tails:
            values = [
                evaluator.fixed(o, belief, done, used, remaining) for o in self.recourse_tails
            ]
            k = max(range(len(values)), key=lambda k: (values[k][0], -values[k][1]))
            incumbent = self.recourse_tails[k]
            prefix = tuple(self.executed)
            incumbent = (*prefix, *(k for k in incumbent if k not in prefix))
            retained_floor = values[k][0]
            retained_evaluations = len(values)
            # Reserve one slot, rather than silently doubling the proposal budget.
            orders = tuple(dict.fromkeys((*orders[: self.samples - 1], incumbent)))
        if self.recourse and (self.repair or self.last_order is None):
            scores = evaluator.scores(orders, belief, done, used, remaining)
            best = max(scores, key=lambda s: (s.probability, -s.duration), default=None)
            i, p, cost = (best.action, best.probability, best.duration) if best else (None, 0, 0)
            if best and best.report_choices:
                # Save a nominal tail for audit/no-repair, never dispatch its
                # report-specific choice until the actual report arrives.
                branch = max(best.report_choices, key=lambda item: item[2])
                tail = orders[branch[1]]
            else:
                tail = orders[0]
        else:
            values = [evaluator.fixed(o, belief, done, used, remaining) for o in orders]
            k = max(range(len(orders)), key=lambda k: (values[k][0], -values[k][1]))
            p, cost = values[k]
            enabled = set(evaluator.enabled(done, used, remaining))
            tail = orders[k]
            i = next((i for i in tail if i in enabled), None)
            scores, best = (), None
        if retained_floor is not None and p + 1e-10 < retained_floor:
            raise RuntimeError("Causal repair violated its retained policy lower bound")
        if best and best.report_choices:
            self.recourse_tails = tuple(
                dict.fromkeys(orders[k] for _, k, _, _ in best.report_choices)
            )
        else:
            self.recourse_tails = (tail,)
        old_action = None
        if self.last_order:
            enabled = set(evaluator.enabled(done, used, remaining))
            old_action = next((k for k in self.last_order if k in enabled), None)
        old_score = next((s.probability for s in scores if s.action == old_action), p)
        # Executed prefix is immutable; only future priority entries change.
        if i is not None:
            prefix = tuple(self.executed)
            self.last_order = (*prefix, i, *(k for k in tail if k not in {*prefix, i}))
        self.audit.append(
            dict(
                proposal=self.proposal,
                belief=list(belief),
                completed=sorted(done),
                attempts=list(used),
                remaining=remaining,
                unavailable=sorted(evaluator.unavailable),
                order=self.last_order,
                probability=p,
                candidate_count=len(orders),
                retained_floor=retained_floor,
                retained_evaluations=retained_evaluations,
                recourse_tails=[list(o) for o in self.recourse_tails],
                evaluator_states=evaluator.visited,
                causal_recourse=bool(self.recourse),
                commitment_regret=max(0.0, p - old_score),
                report_choices=best.report_choices if best else (),
                planning_seconds=time.perf_counter() - started,
                **info,
            )
        )
        if (time.perf_counter() - started) * 1000 > self.planning_budget_ms:
            from .task_planner import PlanningBudgetExceeded

            raise PlanningBudgetExceeded("Mission proposal/ranking time budget exceeded")
        action = model.actions[i].name if i is not None and p > 0 else None
        return MissionDecision(
            action,
            p,
            cost,
            evaluator.visited,
            "causal_suffix_repair" if action else "no_feasible_continuation",
        )
