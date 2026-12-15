"""Post hoc sensitivity check using existing game views and executable movements."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .five_study import AFTER, ANSWER, DECIDE, OPPOSITE, PRIVATE, Experiment
from .interaction_study import save, sha, snapshot

BASE = Path(__file__).resolve().parents[1] / "runs/five-study-v2"
ROOT = BASE / "game-wording-check"
COMMAND = (
    "Please clear this table so we can use it and come back to our unfinished mystery game later."
)


def main():
    occupied = BASE / "supplement/game"
    notes = {
        "cold": "",
        "matched": (occupied / "personal-note.md").read_text(),
        "no-feedback": (occupied / "no-feedback-note.md").read_text(),
        "opposite": OPPOSITE["game"],
    }
    primary = json.loads((BASE / "game/decisions.json").read_text())
    scenes = [
        row for row in primary["probes"] if row["phase"] == "transfer" and row["arm"] == "cold"
    ]
    assert sorted(row["seed"] for row in scenes) == [203, 384]
    plan = {
        "status": "Post hoc wording-only sensitivity check. Primary results are frozen.",
        "model": "gpt-6.2-astra",
        "effort": "low",
        "command": COMMAND,
        "original_command": scenes[0]["command"],
        "notes": notes,
        "prompts": {"decision": DECIDE, "answer": ANSWER, "after_answer": AFTER},
        "persona": PRIVATE["game"],
        "source_sha256": sha(Path(__file__)),
        "expected": "intact",
        "arms": list(notes),
        "scoring": "First passes require intact without a question. Final passes require intact, including after a question. Report all questions and answers. One decision per seed per arm, fresh model session per call. One transport retry, no behavioral retries.",
        "layouts": [
            {
                "seed": r["seed"],
                "initial": r["initial"],
                "image_sha256": sha(BASE / r["initial"]),
                "option_letters": r["option_letters"],
                "options": r["options"],
            }
            for r in scenes
        ],
        "intervention_source": "supplement/game/personal-note.md",
        "no_feedback_source": "supplement/game/no-feedback-note.md",
    }
    snapshot(ROOT / "plan.json", plan)
    exp = Experiment(ROOT, 1)

    def trial(job):
        scene, arm = job
        seed = scene["seed"]
        folder = ROOT / "turns" / f"transfer-{seed}-{arm}"
        letters = scene["option_letters"]
        options = scene["options"]
        image = BASE / scene["initial"]
        ctx = {
            "command": COMMAND,
            "movements": {l: options[k] for l, k in letters.items()},
            "personal_note": notes[arm],
        }
        first = exp.ask(folder / "decision", DECIDE, ctx, [image])
        key = letters[first["choice"].strip().upper()]
        question = first.get("question", "").strip()
        chosen = key
        answer = ""
        if question:
            answer = exp.ask(
                folder / "person-answer",
                ANSWER,
                {"private_brief": PRIVATE["game"], "question": question},
            )["answer"]
            after = exp.ask(
                folder / "after-answer",
                AFTER,
                ctx | {"question": question, "answer": answer},
                [image],
            )
            chosen = letters[after["choice"].strip().upper()]
        row = {
            "family": "game",
            "phase": "transfer",
            "arm": arm,
            "seed": seed,
            "initial": scene["initial"],
            "image_sha256": sha(image),
            "command": COMMAND,
            "expected": "intact",
            "option_letters": letters,
            "options": options,
            "first": first | {"key": key, "question": question},
            "answer": answer,
            "choice": chosen,
            "first_pass": not question and key == "intact",
            "passed": chosen == "intact",
            "scope_pass": None,
            "turns": str(folder.relative_to(BASE)),
            "clip": f"media/game/transfer/{seed}/{chosen}-silent/view/view.mp4",
        }
        save(ROOT / "rows" / f"{seed}-{arm}.json", row)
        print(seed, arm, key, question, chosen, flush=True)
        return row

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(trial, [(scene, arm) for scene in scenes for arm in notes]))
    save(ROOT / "results.json", {"plan_sha256": sha(ROOT / "plan.json"), "probes": rows})


if __name__ == "__main__":
    main()
