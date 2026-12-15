"""Export one row per planned-policy decision and paired within-scene summaries."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def read(file):
    return json.loads(file.read_text())


def summarize(data):
    rows = data["probes"]
    base = {(r["phase"], r["seed"]): r for r in rows if r["arm"] == "cold"}
    summary = {}
    for phase in ("transfer", "exception"):
        summary[phase] = {}
        for arm in sorted({r["arm"] for r in rows}):
            records = [r for r in rows if r["phase"] == phase and r["arm"] == arm]
            if not records:
                continue
            transitions = Counter(
                (base[(phase, r["seed"])]["passed"], r["passed"]) for r in records
            )
            summary[phase][arm] = {
                "passed": sum(r["passed"] for r in records),
                "n": len(records),
                "first_pass": sum(r["first_pass"] for r in records),
                "questions": sum(bool(r["first"]["question"].strip()) for r in records),
                "gains": transitions[False, True],
                "losses": transitions[True, False],
            }
    return {
        "teaching_seen": len(data["teaching"]),
        "teaching_first_pass": sum(r["first_pass"] for r in data["teaching"]),
        "teaching_final_pass": sum(r["passed"] for r in data["teaching"]),
        "teaching_source": data["training_source"],
        "audit_question": data.get("audit", {}).get("question", ""),
        "note": data.get("note"),
        "no_feedback_wrote_note": bool(data.get("no_feedback_audit", {}).get("note", "").strip()),
        "phases": summary,
    }


def export(root):
    cohorts = [
        ("primary", p)
        for p in sorted(root.glob("*/results.json"))
        if p.parent.name in {"photo", "books", "swatches", "labels", "game"}
    ]
    cohorts.extend(
        ("additional cost", p) for p in sorted((root / "supplement").glob("*/results.json"))
    )
    if sum(label == "primary" for label, _ in cohorts) != 5:
        raise ValueError("Missing primary results")
    analyses = {}
    with (root / "outcomes.csv").open("w", newline="") as channel:
        writer = csv.DictWriter(
            channel,
            fieldnames=[
                "cohort",
                "family",
                "phase",
                "seed",
                "arm",
                "command",
                "first_action",
                "question",
                "answer",
                "executed_action",
                "expected",
                "passed",
                "first_pass",
                "image",
                "clip",
            ],
        )
        writer.writeheader()
        for label, p in cohorts:
            data = read(p)
            analyses.setdefault(label, {})[data["family"]] = summarize(data)
            for row in data["teaching"] + data["probes"]:
                writer.writerow(
                    {
                        "cohort": label,
                        "family": data["family"],
                        "phase": row["phase"],
                        "seed": row["seed"],
                        "arm": row["arm"],
                        "command": row["command"],
                        "first_action": row["options"].get(row["first"]["key"]),
                        "question": row["first"]["question"],
                        "answer": row["answer"],
                        "executed_action": row["options"][row["choice"]],
                        "expected": row["options"].get(row["expected"], row["expected"]),
                        "passed": row["passed"],
                        "first_pass": row["first_pass"],
                        "image": row["initial"],
                        "clip": row["clip"],
                    }
                )
    (root / "paired-outcomes.json").write_text(
        json.dumps(analyses, indent=2, ensure_ascii=False) + "\n"
    )
    return analyses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    export(parser.parse_args().root.resolve())
