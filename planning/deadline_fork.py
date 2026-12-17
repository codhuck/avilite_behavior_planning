"""Optional empirical deadline check for the stopped two-road experiment."""

from dataclasses import dataclass, replace

from .fork_selector import ForkSelector, ForkView, Pair, Ranking


@dataclass(frozen=True)
class DeadlineReview:
    ranking: Ranking
    support: int
    main_only: int
    branch_only: int


class DeadlineForkSelector:
    """Review a point estimate with paired timing errors from past trials.

    Keep the base policy for sparse observations and ties. Changing the request
    requires a faster alternative and a net gain that survives removal of any
    one pair. Motion admission remains the responsibility of the behavior tree.
    """

    def __init__(self, base: ForkSelector, calibration: list[Pair]):
        self.base = base
        residuals = {True: [], False: []}
        for pair in calibration:
            predicted = base.rank(pair.scene, wait_s=pair.preparation_s)
            residuals[pair.scene.moving].append(
                (pair.main_s - predicted.main_s, pair.branch_s - predicted.branch_s)
            )
        self._residuals = {k: tuple(rows) for k, rows in residuals.items()}

    def review(self, scene: ForkView | None, state: str) -> DeadlineReview | None:
        ranking = self.base.select(scene, state)
        if scene is None or ranking is None:
            return None
        return self._compare(scene, ranking)

    def rank(self, scene: ForkView, *, wait_s: float) -> Ranking:
        return self._compare(scene, self.base.rank(scene, wait_s=wait_s)).ranking

    def _compare(self, scene: ForkView, ranking: Ranking) -> DeadlineReview:
        rows = self._residuals[scene.moving]
        main_only = branch_only = 0
        for main_error, branch_error in rows:
            main_ok = ranking.main_s + main_error <= scene.budget
            branch_ok = ranking.branch_s + branch_error <= scene.budget
            main_only += int(main_ok and not branch_ok)
            branch_only += int(branch_ok and not main_ok)
        if (
            len(rows) >= 4
            and branch_only - main_only >= 2
            and ranking.branch_s + 0.25 < ranking.main_s
        ):
            ranking = replace(ranking, road="branch")
        return DeadlineReview(ranking, len(rows), main_only, branch_only)

    def select(self, scene: ForkView | None, state: str) -> Ranking | None:
        result = self.review(scene, state)
        return result.ranking if result is not None else None
