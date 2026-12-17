"""Explicit conversion for the two-stop MissionContract fixtures."""

from dataclasses import replace

from .grounding import MissionContract
from .passenger import Trip


def adapt_contract(contract: MissionContract, site, *, drops, parks, preferred=None):
    """Restrict the surveyed site to exactly the legacy set of authorized goals."""

    def translate(keys, mapping, known):
        if any(k not in mapping or mapping[k] not in known for k in keys):
            raise ValueError("Missing legacy destination mapping")
        translated = tuple(mapping[k] for k in keys)
        if len(set(translated)) != len(translated):
            raise ValueError("Ambiguous legacy destination mapping")
        return translated

    stops = translate(contract.drops, drops, site.stops)
    bays = translate(contract.parks, parks, site.bays)
    if preferred is not None and preferred not in contract.drops:
        raise ValueError("Requested stop outside the contract")
    target = drops[preferred] if preferred is not None else stops[0]
    restricted = replace(
        site,
        name=f"{site.name}/{','.join(stops)}/{','.join(bays)}",
        stops={key: site.stops[key] for key in stops},
        entrances={key: site.entrances[key] for key in stops},
        bays={key: site.bays[key] for key in bays},
    )
    return restricted, Trip(
        target, True, alternative_allowed=len(stops) > 1, park_by=contract.deadline
    )
