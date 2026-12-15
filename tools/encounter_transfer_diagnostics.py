"""Count coverage, forecasts, upstream compute and the execution ceiling of each method."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean

from tools import encounter_transfer as e
from tools.check_repeated_evidence import verify_turn
from visual_prefs.interaction_study import load


def usage(folder):
    thread, _ = verify_turn(folder)
    for path in folder.glob("session/*/attempt-*/result.json"):
        if load(path)["thread_id"] != thread:
            continue
        for line in (path.parent / "events.jsonl").read_text().splitlines():
            event = json.loads(line)
            if event.get("type") == "turn.completed":
                return event["usage"]["input_tokens"], event["usage"]["output_tokens"]
    raise ValueError(f"Missing completed usage at {folder}")


def summarize(rows):
    explicit = {}
    for section, family, expected in (
        ("explicit-control", "books", 16),
        ("explicit-control", "packing", 24),
        ("perception-control", "books", 16),
    ):
        paths = list((e.ROOT / section / family).glob("*/*/score.json"))
        if len(paths) != expected:
            raise RuntimeError(
                f"Explicit capability still outstanding for {family}: {len(paths)}/{expected}"
            )
        outcomes = []
        for path in paths:
            verify_turn(path.parent / "controller")
            row = load(path)
            outcome = load(path.parent / "physical.json")
            assert row["target"] == e.s.target(family, row["layout"], row["profile"])
            assert row["match"] == bool(
                outcome["task_complete"] and outcome["choice"] == row["target"]
            )
            outcomes.append(row)
        key = family if section == "explicit-control" else "books by description"
        explicit[key] = dict(
            matches=sum(r["match"] for r in outcomes),
            complete=sum(r["complete"] for r in outcomes),
            n=expected,
            per_profile={p: sum(r["match"] for r in outcomes if r["profile"] == p) for p in "ab"},
        )
    costs = {}
    for method in e.FINAL:
        sub = [r for r in rows if r["study"] == "replication" and r["method"] == method]
        controllers = {Path(r["folder"]) / "controller" for r in sub}
        writers = {e.ROOT / "writers" / r["note_key"] for r in sub if r["note_key"]}
        proposals = (
            {e.ROOT / "proposals" / str(r["layout"]) / "generator" for r in sub}
            if method in ("predictor", "preview")
            else set()
        )
        actor_tokens = [usage(p) for p in controllers]
        prep_tokens = [usage(p) for p in writers | proposals]
        costs[method] = dict(
            decisions=len(controllers),
            preparation_calls=len(writers | proposals),
            mean_controller_input=round(mean(t[0] for t in actor_tokens)),
            input_with_prep_per_decision=round(
                sum(t[0] for t in actor_tokens + prep_tokens) / len(controllers)
            ),
            output_with_prep_per_decision=round(
                sum(t[1] for t in actor_tokens + prep_tokens) / len(controllers)
            ),
            extra_candidate_executions=3 * len(proposals),
        )
    forecasts = {}
    for study in ("replication", "new-history", "cross-task"):
        sub = [r for r in rows if r["study"] == study and r["method"] == "predictor"]
        brier = []
        covered = 0
        feasible = 0
        for r in sub:
            folder = Path(r["folder"])
            probs = load(folder / "controller/reply.json").get("probabilities", [])
            if study == "cross-task":
                # Camera-order mapping comes from the matched preview pair.
                import random

                order = list(range(2))
                random.Random(f"transfer-alternatives-{r['family']}-{r['layout']}").shuffle(order)
                if r["family"] == "books":
                    outcomes = [f"volume{i}" for i in order]
                else:
                    outcomes = [e.s.target(r["family"], r["layout"], ("a", "b")[i]) for i in order]
            else:
                outcomes = load(folder / "candidate-choices.json")
            covered += r["target"] in outcomes
            available = [i for i, v in enumerate(outcomes) if v is not None]
            feasible += len(available)
            if available and len(probs) == len(outcomes):
                brier.append(
                    mean((probs[i] - int(outcomes[i] != r["target"])) ** 2 for i in available)
                )
        forecasts[study] = dict(
            n=len(sub),
            target_in_previews=covered,
            feasible_outcomes=feasible,
            decisions_with_forecast=len(brier),
            brier=mean(brier) if brier else None,
        )
    failures = {}
    for study in ("replication", "new-history"):
        counts = {}
        for r in (r for r in rows if r["study"] == study):
            bins = counts.setdefault(r["method"], Counter())
            if r["complete"]:
                bins["complete_correct" if r["match"] else "complete_wrong"] += 1
                continue
            physical = load(Path(r["folder"]) / "physical.json")
            order, sleeve, _ = e.s.PACK[r["layout"]]
            points = [-255, 0, 255]
            proposed = {}
            # Only decode unambiguous pickup-to-shelf assignments, independently
            # of prose. Do not assign intent to an arbitrary or multi-stage policy.
            for move in physical.get("moves", []):
                sx, sy, dx, dy = move[:4]
                source = min(range(3), key=lambda j: abs(points[j] - sx))
                dest = min(range(3), key=lambda j: abs(points[j] - dx))
                if (
                    max(
                        abs(sx - points[source]),
                        abs(dx - points[dest]),
                        abs(sy + 174),
                        abs(dy - 50),
                    )
                    > 24
                    or dest in proposed
                ):
                    break
                proposed[dest] = f"item{order[source]}"
            if len(set(proposed.values())) != 3 or len(physical.get("moves", [])) != 3:
                bins["incomplete_plan_unresolved"] += 1
            elif proposed[sleeve] == r["target"]:
                bins["incomplete_correct_commanded_target"] += 1
            else:
                bins["incomplete_wrong_commanded_target"] += 1
        failures[study] = counts
    return dict(explicit=explicit, costs=costs, forecasts=forecasts, failure_modes=failures)
