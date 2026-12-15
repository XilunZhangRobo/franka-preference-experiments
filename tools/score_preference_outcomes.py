"""Read frozen native-study receipts using the current outcome-only protocol."""

import argparse
from pathlib import Path

from visual_prefs.interaction_study import load, save


def outcome(receipt):
    measures = receipt["measures"]
    return {
        "family": receipt["family"],
        "phase": receipt["phase"],
        "condition": receipt["arm"],
        "task_completed": measures["task_complete"],
        "behavior_matched_preference": measures["preference_match"],
        "completed_as_preferred": measures["task_complete"] and measures["preference_match"],
        "clarifications": len(receipt["questions"]),
        "controller_stop": receipt["stop"],
        "historical_composite": receipt["matched"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("studies", type=Path, nargs="+")
    args = parser.parse_args()
    studies = {p.name: [outcome(row) for row in load(p / "results.json")] for p in args.studies}
    save(args.output, studies)


if __name__ == "__main__":
    main()
