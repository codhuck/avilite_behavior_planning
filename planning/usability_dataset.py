"""Integrity checks shared by completion-model fitting and evaluation."""

import numpy as np

from .discrete_diffusion import FEATURES


def validate_outcomes(data):
    """Refuse partial counterfactual groups, split leakage and inconsistent labels."""
    if data.get("schema") not in {1, 2} or data.get("complete") is False:
        raise ValueError("Incomplete or unsupported outcome collection")
    splits = data.get("splits", {})
    if set(splits) != {"train", "validation", "test"}:
        raise ValueError("Three geometry splits required")
    owner = {}
    for split, ids in splits.items():
        if not ids:
            raise ValueError("Empty geometry split")
        for geometry in ids:
            if geometry in owner:
                raise ValueError("Duplicate geometry or split leakage")
            owner[geometry] = split
    groups = {key: [] for key in owner}
    for row in data["records"]:
        geometry = row["geometry_id"]
        if geometry not in owner or owner[geometry] != row["split"]:
            raise ValueError("Record does not match declared split")
        x = np.asarray(row["features"], dtype=float)
        if x.shape != (len(FEATURES),) or not np.isfinite(x).all():
            raise ValueError("Invalid outcome features")
        success = (
            row["state"] == "COMPLETE" and not row["collisions"] and not row["boundary_violations"]
        )
        if not isinstance(row["success"], bool) or row["success"] != success:
            raise ValueError("Inconsistent physical outcome")
        if not np.isclose(x[2] * 120, row["deadline"]):
            raise ValueError("Deadline differs from model input")
        groups[geometry].append(row)
    fingerprints = {}
    for geometry, rows in groups.items():
        if len(rows) != 8 or {r["action_index"] for r in rows} != set(range(8)):
            raise ValueError("Incomplete or duplicate action group")
        ordered = sorted(rows, key=lambda r: r["action_index"])
        fixed = [0, 1, 2, 3, *range(8, 20)]
        context = np.asarray(ordered[0]["features"])[fixed]
        for i, row in enumerate(ordered):
            x = row["features"]
            if not np.allclose(np.asarray(x)[fixed], context):
                raise ValueError("Counterfactual actions have different contexts")
            expected = (float(i // 4), (0.3, 1.0)[(i // 2) % 2], float(i % 2))
            if not np.allclose(np.asarray(x)[[5, 6, 7]], expected):
                raise ValueError("Action index and features disagree")
        # Goal-relative geometry, bay size and occupancy; IDs alone cannot hide copies.
        fingerprint = tuple(round(float(v), 6) for v in ordered[0]["features"][8:16])
        if fingerprint in fingerprints and fingerprints[fingerprint] != owner[geometry]:
            raise ValueError("Equivalent geometry crosses dataset splits")
        fingerprints[fingerprint] = owner[geometry]
    return groups
