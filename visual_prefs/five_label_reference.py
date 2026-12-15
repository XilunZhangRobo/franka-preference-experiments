"""Isolate uncertainty about which approved design the speaker means."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .five_study import AFTER, ANSWER, DECIDE, PRIVATE, Experiment, load
from .interaction_study import save, snapshot


def run(root):
    data = load(root / "labels/decisions.json")
    folder = root / "label-reference-check"
    command = "The finished invitation beside the jig is the exact design I approved this morning. Run another batch from that example."
    persona = (
        PRIVATE["labels"]
        + " The finished invitation beside the jig is the exact sample I personally approved this morning."
    )
    snapshot(
        folder / "plan.json",
        {
            "purpose": "Post hoc control checking ambiguity over the referring expression in the original scope prompt. Original scores retained.",
            "command": command,
            "person_brief": persona,
            "seeds": [407, 588],
            "arms": ["cold", "matched"],
            "prompt": DECIDE,
            "success": "Load next blank directly, without asking. Same held-out image bytes, menus and old note. No fit or selection on this retest.",
        },
    )
    exp = Experiment(root, 1)

    def check(row):
        src = root / row["turns"] / "decision/input.json"
        ctx = load(src)["context"] | {"command": command}
        img = root / row["initial"]
        turn = folder / (str(row["seed"]) + "-" + row["arm"])
        first = exp.ask(turn / "decision", DECIDE, ctx, [img])
        key = row["option_letters"][first["choice"].upper().strip()]
        question = str(first.get("question", "")).strip()
        answer = ""
        if question:
            answer = exp.ask(
                turn / "person-answer", ANSWER, {"private_brief": persona, "question": question}
            )["answer"]
            last = exp.ask(
                turn / "after-answer", AFTER, ctx | {"question": question, "answer": answer}, [img]
            )
            key = row["option_letters"][last["choice"].upper().strip()]
        return {
            "arm": row["arm"],
            "seed": row["seed"],
            "first": first,
            "choice": key,
            "answer": answer,
            "initial": row["initial"],
            "turns": exp.rel(turn),
            "passed": not question and key == "proceed",
        }

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(
            pool.map(
                check,
                [
                    r
                    for r in data["probes"]
                    if r["phase"] == "exception" and r["arm"] in {"cold", "matched"}
                ],
            )
        )
    save(folder / "results.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root.resolve())
