"""Tolerant verification of the original development arrays across math libraries."""

import hashlib
import json
import numpy as np
from .dataio import DATA


def snapshot(batch, leg):
    labels = hashlib.sha256()
    for key in (
        ("date", "side")
        if leg == "single"
        else ("date", "series", "side", "strike", "hedge_side", "hedge_strike")
    ):
        a = np.asarray(batch[key])
        content = (
            "|".join(a).encode() if a.dtype.kind == "U" else a.astype("<f8").tobytes()
        )
        labels.update(key.encode() + b"\0" + content)
    fields = (
        ("y", "move", "fee", "a", "x", "tree")
        if leg == "single"
        else (
            "y",
            "move",
            "fee",
            "option_mid",
            "spread",
            "option_fee",
            "cost",
            "av",
            "fb",
            "ca",
            "ch",
            "tree",
        )
    )
    moments = {}
    for key in fields:
        a = np.asarray(batch[key], float).reshape(len(batch["date"]), -1)
        moments[key] = np.vstack(
            (a.mean(axis=0), np.sqrt(np.mean(a * a, axis=0)), np.max(abs(a), axis=0))
        ).tolist()
    return dict(n=len(batch["date"]), ids=labels.hexdigest(), moments=moments)


def check_development(batch, era, leg):
    expected = json.loads((DATA / "durable_training_checks.json").read_text())[era][leg]
    got = snapshot(batch, leg)
    if got["ids"] != expected["ids"] or got["n"] != expected["n"]:
        raise ValueError("Development contracts differ from the frozen panel: " + leg)
    for key, a in got["moments"].items():
        if not np.allclose(a, expected["moments"][key], rtol=3e-6, atol=3e-7):
            raise ValueError(
                "Development features differ from the CPU reference: " + leg + "/" + key
            )
