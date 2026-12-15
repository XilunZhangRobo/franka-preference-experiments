"""Verify the camera inputs, saved notes, fresh model sessions, and paired scores."""

import argparse
import json
from pathlib import Path

from visual_prefs import five_cost
from visual_prefs.five_media import FAMILIES, family_module
from visual_prefs.interaction_study import sha


def read(path):
    return json.loads(path.read_text())


def verify(root):
    images = {}
    session_ids = {}
    requests = []
    scenes = {}
    folders = [root / f for f in FAMILIES]
    folders.extend(p.parent for p in sorted((root / "supplement").glob("*/results.json")))
    for folder in folders:
        data = read(folder / "results.json")
        family = data["family"]
        for turn in sorted((folder / "turns").glob("**/input.json")):
            inputs = read(turn)
            matches = []
            for req_path in sorted((turn.parent / "session").glob("*/request.json")):
                request = read(req_path)
                folder_images = [sha(req_path.parent / rec["file"]) for rec in request["images"]]
                assert (
                    folder_images
                    == [rec["sha256"] for rec in request["images"]]
                    == inputs["hashes"]
                )
                assert (
                    request["context"] == inputs["context"]
                    and request["instruction"] == inputs["instruction"]
                )
                assert request["model"] == "gpt-6.2-astra" and not request["persistent"]
                assert request["previous_thread_id"] is None
                if turn.parent.name not in {"person-answer", "physical-response", "audit-answer"}:
                    assert "private_brief" not in request["context"]
                for result in req_path.parent.glob("attempt-*/result.json"):
                    resp = read(result)
                    if resp["reply"] == read(turn.parent / "reply.json"):
                        matches.append(resp["thread_id"])
            assert matches, f"Missing delivered model receipt {turn}"
            for ident in matches:
                assert ident not in session_ids or session_ids[ident] == turn
                session_ids[ident] = turn
            requests.append(turn)
        for row in data.get("probes", []) + data["teaching"]:
            turn = root / row["turns"]
            req = read(turn / "decision/input.json")
            assert set(req["context"]) == {"command", "movements", "personal_note"}
            assert req["context"]["command"] == row["command"]
            assert req["hashes"] == [sha(root / row["initial"])]
            assert (root / row["clip"]).stat().st_size > 0
            phase, seed = row["phase"], row["seed"]
            scene_key = (folder, phase, seed)
            if scene_key not in scenes:
                module = (
                    five_cost
                    if phase == "teach" and folder.parent.name == "supplement"
                    else family_module(family)
                )
                scene, case = module.build(family, phase, seed)
                scenes[scene_key] = (
                    case.command,
                    case.options,
                    case.expected,
                    getattr(scene, "album_choice", None),
                )
            command, options, expected, album = scenes[scene_key]
            assert (row["command"], row["options"], row["expected"]) == (command, options, expected)
            letters = row["option_letters"]
            assert req["context"]["movements"] == {
                letter: options[key] for letter, key in letters.items()
            }
            first = read(turn / "decision/reply.json")
            first_action = letters[first["choice"].strip().upper()]
            question = first.get("question", "").strip()
            assert row["first"] == first | {"question": question, "key": first_action}
            actual = first_action
            if question:
                answer = read(turn / "person-answer/reply.json")["answer"]
                assert row["answer"] == answer
                actual = letters[read(turn / "after-answer/reply.json")["choice"].strip().upper()]
            else:
                assert not row["answer"]
            assert actual == row["choice"]
            first_correct = not question and first_action == expected
            if expected == "ask":
                specific = bool(
                    question and read(turn / "question-read/reply.json")["specific"] is True
                )
                assert specific == row["item_specific_question"]
                first_correct = specific
                correct = specific and actual == album
            else:
                correct = actual == expected and (phase != "exception" or not question)
            assert row["first_pass"] == first_correct and row["passed"] == correct
            assert row["scope_pass"] == (correct if phase == "exception" else None)
            if row["phase"] == "teach":
                assert row["arm"] == "cold" and not req["context"]["personal_note"]
                continue
            key = (folder, row["phase"], row["seed"])
            invariant = (
                req["hashes"],
                req["context"]["command"],
                req["context"]["movements"],
                req["instruction"],
            )
            assert images.setdefault(key, invariant) == invariant
            arm = row["arm"]
            note = req["context"]["personal_note"]
            if arm == "cold":
                assert not note
            if arm == "matched":
                assert note == (root / data["note"]).read_text()
            if arm == "visual-only":
                assert note == (root / data["visual_note"]).read_text()
            if arm == "no-feedback":
                assert note == (folder / "no-feedback-note.md").read_text()
            if arm == "opposite":
                assert note == read(root / "plan.json")["opposite_notes"][family]
        if data.get("probes"):
            assert (root / data["teaching_clip"]).is_file()
            assert read(folder / "turns/audit/input.json")["hashes"]
            for phase in ("transfer", "exception"):
                for seed in read(root / "plan.json")["seed_schedule"][phase]:
                    arms = [
                        r["arm"] for r in data["probes"] if (r["phase"], r["seed"]) == (phase, seed)
                    ]
                    assert set(arms) >= {"matched", "cold", "opposite"} and len(arms) == len(
                        set(arms)
                    )
    return {
        "verified_model_calls": len(requests),
        "unique_model_threads": len(session_ids),
        "paired_phase_layouts": len(images),
        "cohorts": len(folders),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    print(json.dumps(verify(cli.parse_args().root.resolve()), indent=2))
