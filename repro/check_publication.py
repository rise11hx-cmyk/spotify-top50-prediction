"""Read-only checks of the numerical claims and files used in the publication."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def select(table, **fields):
    matching = [row for row in table if all(row[field] == str(value) for field, value in fields.items())]
    if len(matching) != 1:
        raise ValueError(f"Expected one row for {fields}, found {len(matching)}")
    return matching[0]


def display(row, key):
    return format(float(row[key]), ".3f")


def verify_metrics():
    original = rows("source/stage2/results/metrics_CDE.csv")
    assert Counter(x["split"] for x in original) == {"C": 7, "D": 7, "E": 7}
    for row in original:
        tp, fp, tn, fn = (int(row[key]) for key in ("tp", "fp", "tn", "fn"))
        assert tp + fp + tn + fn == int(row["n"])
        assert tp + fn == int(row["positives"])
        assert math.isclose(float(row["f1"]), 2 * tp / (2 * tp + fp + fn), abs_tol=1e-14)
    for split, total, events, score in [("D", "571", "46", "0.667"), ("E", "1079", "57", "0.427")]:
        row = select(original, split=split, family="LR")
        assert row["n"] == total and row["positives"] == events and display(row, "f1") == score
    leads = {"D": "RF", "E": "LR"}
    for split in leads:
        part = [r for r in original if r["split"] == split]
        assert max(part, key=lambda r: float(r["f1"]))["family"] == leads[split]
        assert max(part, key=lambda r: float(r["ap"]))["family"] == "LR"

    path = rows("source/stage3/figures/data/fig04_daily_paths.csv")
    profiles = [row for row in path if row["state"] == "3" and row["offset_from_break"] == "0"]
    assert len(profiles) == 3 and sum(int(row["denominator"]) for row in profiles) == 440

    followup = rows("research/results/paired_intervals.csv")
    comparisons = [
        (7, "D", "HGB minus LR | daily", "0.031"),
        (7, "E", "HGB minus LR | daily", "0.021"),
        (7, "D", "HGB minus LR | engineered", "-0.062"),
        (7, "E", "HGB minus LR | engineered", "-0.048"),
        (14, "E", "fresh minus stale | HGB", "0.243"),
        (14, "E", "HGB minus LR | fresh", "0.166"),
    ]
    for day, split, contrast, delta in comparisons:
        row = select(followup, landmark=day, split=split, contrast=contrast, metric="AP", block_months=1)
        assert display(row, "delta") == delta
    row = select(followup, landmark=21, split="E", contrast="HGB minus LR | fresh", metric="AP", block_months=1)
    assert float(row["delta"]) < 0
    row = select(followup, landmark=14, split="E", contrast="HGB minus LR | fresh", metric="AP", block_months=1)
    assert [display(row, k) for k in ("low", "high")] == ["0.035", "0.320"]

    bonus = rows("Bonus/results/day7_metrics.csv")
    for model, d, e in [("LR_06", "0.729", "0.464"), ("TabM", "0.669", "0.436"),
                        ("TabICLv2", "0.672", "0.473")]:
        assert [display(select(bonus, model=model, split=s), "ap") for s in ("D", "E")] == [d, e]
    policies = rows("Bonus/monitoring/results/policy_metrics.csv")
    base = select(policies, split="E", extra_rate="0.03", policy="base", matched="False")
    updated = select(policies, split="E", extra_rate="0.03", policy="updated", matched="False")
    assert (base["tp"], updated["tp"], updated["positives"], updated["alerts"],
            updated["extra_fp"], float(updated["median_extra_lead_days_given_extra_tp"])) == (
        "25", "42", "57", "108", "31", 2.0
    )
    return {"frozen_metrics": len(original), "profile_outcomes": 440,
            "followup_interval_rows": len(followup), "bonus_models_audited": 3}


def verify_links():
    count = 0
    sources = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
    for source in sources:
        text = source.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^ \n)]+)\)", text):
            if re.match(r"^(?:[a-z]+:|#)", target):
                continue
            path = (source.parent / target.split("#", 1)[0]).resolve()
            if not path.is_relative_to(ROOT) or not path.exists():
                raise FileNotFoundError(f"{source.relative_to(ROOT)}: {target}")
            count += 1
    return count


def verify_manifest():
    manifest = json.loads((ROOT / "FILE_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest
    for name, expected in manifest.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise FileNotFoundError(name)
        with path.open("rb") as stream:
            actual = {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
        if expected != actual:
            raise ValueError(f"Manifest mismatch: {name}")
    return len(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", action="store_true", help="Verify every packaged file as well.")
    args = parser.parse_args()
    evidence = verify_metrics()
    evidence["local_document_links"] = verify_links()
    if args.manifest:
        evidence["manifest_files"] = verify_manifest()
    print(json.dumps({"status": "passed", **evidence}, indent=2))
