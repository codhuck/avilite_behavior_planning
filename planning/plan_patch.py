"""Addressable text infilling contract following Plan-and-Patch section 4.1.

This module implements span bookkeeping, not DreamReasoner inference. Offsets
are Python character offsets; a tokenizer must supply the separate token count
used to size each diffusion canvas. No generated text is executed here.
"""

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class RepairSpan:
    identity: str
    start: int
    end: int
    token_count: int

    def __post_init__(self):
        if (
            not isinstance(self.identity, str)
            or not self.identity
            or any(type(x) is not int for x in (self.start, self.end, self.token_count))
            or self.start < 0
            or self.end <= self.start
            or self.token_count < 1
        ):
            raise ValueError("Invalid addressable repair span")


@dataclass(frozen=True)
class TextRepair:
    """Immutable source and selected disjoint spans; unselected text is retained."""

    source: str
    spans: tuple[RepairSpan, ...]
    feedback: str

    def __post_init__(self):
        object.__setattr__(self, "spans", tuple(self.spans))
        if not isinstance(self.source, str) or not isinstance(self.feedback, str) or not self.spans:
            raise ValueError("Source, feedback and at least one span are required")
        previous = 0
        identities = set()
        for span in self.spans:
            if span.start < previous or span.end > len(self.source) or span.identity in identities:
                raise ValueError("Spans must be ordered, disjoint, in bounds and uniquely named")
            previous = span.end
            identities.add(span.identity)

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.source.encode("utf-8")).hexdigest()

    @property
    def canvas_lengths(self) -> tuple[int, ...]:
        return tuple(2 * span.token_count for span in self.spans)

    def contexts(self) -> tuple[str, ...]:
        """Return exact retained prefix, intervening text and suffix."""
        start, parts = 0, []
        for span in self.spans:
            parts.append(self.source[start : span.start])
            start = span.end
        return (*parts, self.source[start:])

    def apply(self, replacements: dict[str, str], *, source_digest: str) -> str:
        """Apply variable-length replacements atomically against the same source."""
        if source_digest != self.digest:
            raise ValueError("Stale source plan")
        if set(replacements) != {span.identity for span in self.spans}:
            raise ValueError("Provide exactly one replacement for every selected span")
        retained = self.contexts()
        pieces = []
        for i, span in enumerate(self.spans):
            replacement = replacements[span.identity]
            if not isinstance(replacement, str):
                raise ValueError("Replacement must be text")
            pieces.extend((retained[i], replacement))
        return "".join((*pieces, retained[-1]))


def trim_canvas(tokens: tuple[int, ...], *, delete_token: int, capacity: int) -> tuple[int, ...]:
    """Keep tokens before the first deletion marker within one bounded canvas."""
    if capacity < 1 or len(tokens) > capacity:
        raise ValueError("Replacement exceeds its canvas")
    if any(type(t) is not int or t < 0 for t in tokens) or delete_token < 0:
        raise ValueError("Invalid token ID")
    return tuple(tokens[: tokens.index(delete_token)] if delete_token in tokens else tokens)
