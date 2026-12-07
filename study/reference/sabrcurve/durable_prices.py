"""Secondary settlement-price diagnostic on the same historical books."""

import json
from .dataio import DATA
from .endurance_price import price_records, price_summary


def price_windows(era, panel, ntrain, core, progress):
    rule_name = "early_price_rule" if era == "modern" else "durable_early_price_rule"
    rule = json.loads((DATA / (rule_name + ".json")).read_text())
    all_rows = price_records(panel, rule, progress)
    targets = {}
    if era != "extension":
        for key in ("fit", "held"):
            targets["training_" + key] = (all_rows[:ntrain], key)
    if era == "early":
        targets["new_two_years"] = (all_rows[ntrain:], "held")
    elif era == "modern":
        targets["six_years"] = (
            [d for d in all_rows if "20190101" <= d["date"] <= "20241231"],
            "held",
        )
        targets["original"] = (
            [d for d in all_rows if "20261116" <= d["date"] <= "20261204"],
            "held",
        )
    else:
        rows = [r for r in all_rows if "20060101" <= r["date"] <= "20241231"]
        targets["all_extended"] = (rows, "held")
        targets["new_dates"] = ([r for r in rows if r["date"] not in core], "held")
    with progress.stage(
        "Prix TXO | plages de dates et intervalles", len(targets)
    ) as up:
        result = {}
        for i, (name, (days, pick)) in enumerate(targets.items(), 1):
            result[name] = price_summary(days, pick)
            up(i, name)
    return result
