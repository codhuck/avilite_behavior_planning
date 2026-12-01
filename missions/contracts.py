"""Explicit, expiring passenger proposals with acceptance-time revalidation."""

import math
import uuid
from dataclasses import dataclass, replace

from .grounding import MissionContract
from .policy import RecoveryPlanner


@dataclass(frozen=True)
class MissionOffer:
    id: str
    contract: MissionContract
    issued_at: float
    expires_at: float
    changes: tuple  # newly allowed drop-offs, newly allowed parking, deadline extension
    probability_after_reply: float
    proposed_first_action: str


class ContractBroker:
    """Find Pareto-minimal permitted changes; never accept on the passenger's behalf.

    Feasibility is estimated from the completion model, not guaranteed. A reply
    is processed against the current observations and remaining time. No network
    messages are sent by this class.
    """

    def __init__(self, planner: RecoveryPlanner, minimum_probability=0.8):
        if not math.isfinite(minimum_probability) or not 0 < minimum_probability <= 1:
            raise ValueError("Offer probability threshold must be in (0,1]")
        self.planner = planner
        self.minimum_probability = minimum_probability
        self.pending = {}
        self.active_contract = None

    def propose(
        self,
        layout,
        state,
        contract,
        history,
        *,
        reply_budget=10.0,
        drops=("B", "C"),
        parks=("N", "F"),
        extensions=(0, 15, 30, 60),
    ):
        if not math.isfinite(reply_budget) or reply_budget < 0:
            raise ValueError("Reply budget must be finite and nonnegative")
        if any(not math.isfinite(e) or e < 0 for e in extensions):
            raise ValueError("Deadline extensions must be finite and nonnegative")
        self.pending = {}
        self.active_contract = contract
        future = replace(state, now=state.now + reply_budget)
        candidates = []
        for drop in drops:
            for park in parks:
                for extension in sorted(set(extensions)):
                    changes = (
                        int(drop not in contract.drops),
                        int(park not in contract.parks),
                        extension,
                    )
                    if changes == (0, 0, 0):
                        continue
                    proposed = MissionContract((drop,), (park,), contract.deadline + extension)
                    decision = self.planner.choose(layout, future, proposed, history)
                    if (
                        decision.candidate is None
                        or decision.completion_probability < self.minimum_probability
                    ):
                        continue
                    candidates.append(
                        MissionOffer(
                            uuid.uuid4().hex,
                            proposed,
                            state.now,
                            future.now,
                            changes,
                            decision.completion_probability,
                            decision.candidate.key,
                        )
                    )
        # Keep incomparable trade-offs, e.g. another destination on time versus
        # the original destination later. Equal-cost destinations remain choices.
        frontier = [
            a
            for a in candidates
            if not any(
                all(x <= y for x, y in zip(b.changes, a.changes)) and b.changes != a.changes
                for b in candidates
            )
        ]
        frontier.sort(
            key=lambda p: (
                p.changes,
                -p.probability_after_reply,
                p.contract.drops,
                p.contract.parks,
            )
        )
        self.pending = {offer.id: offer for offer in frontier}
        return tuple(frontier)

    def respond(self, offer_id, accepted, layout, state, history):
        if type(accepted) is not bool:
            raise TypeError("A passenger response must be explicitly true or false")
        offer = self.pending.get(offer_id)
        if offer is None:
            raise ValueError("Unknown or already consumed offer")
        if not accepted:
            self.pending.clear()
            return None
        if state.now < offer.issued_at or state.now > offer.expires_at + 1e-8:
            self.pending.clear()
            raise ValueError("Offer expired; obtain a new proposal")
        decision = self.planner.choose(layout, state, offer.contract, history)
        if decision.candidate is None or decision.completion_probability < self.minimum_probability:
            self.pending.clear()
            raise ValueError("Offer is no longer feasible under the current evidence")
        self.active_contract = offer.contract
        self.pending.clear()
        return decision

    def withdraw(self):
        self.pending.clear()
