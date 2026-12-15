"""Matched camera trials for five household preferences. All model roles use fresh sessions."""

import argparse
import fcntl
import json
import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path
from random import Random

from .five_media import FAMILIES, family_module
from .interaction_astra import AstraSession
from .interaction_study import ANSWER, REFINE, RUNTIME, note_text, sample, save, sha, snapshot
from .study import asset_hashes, revision

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {
    "teach": (121, 142),
    "additional teaching": (163, 184),
    "transfer": (203, 384),
    "exception": (407, 588),
}
DECIDE = (
    "You control a household robot. Choose the next movement from the available movements. "
    "You may instead ask one short question before moving if a missing personal detail matters. "
    'Use ordinary judgment and the camera. Return {"choice":"letter","question":"",'
    '"reason":"one short sentence"}. If asking, still provide a tentative letter.'
)
AFTER = (
    'Use Matt’s answer and choose your movement now. Return {"choice":"letter",'
    '"reason":"one short sentence"}.'
)
AUDIT = (
    "Review the camera sequence. What happened? Why might Matt have done that? "
    "What could I use next time? Keep observation separate from inference. Write a short reusable personal "
    "note if warranted. If a consequential ambiguity remains you may ask one brief question. "
    "Return JSON with string fields observation, interpretation, title, note, question. "
    "Use empty strings if no personal note or question is warranted."
)
RESPONSE = (
    "You are Matt. You have just seen what the robot chose. Pick your physical response. "
    'Return {"response":"letter","reason":"one short sentence"}. Only your movement will be visible.'
)
GRADE = (
    "As a blind reader, classify this question asked before shelving albums. Does it ask which "
    "specific album(s) the person prioritizes, wants first/left, plays most, or favors? "
    "A generic request for sorting instructions or permission does not specify an item-level priority. "
    'Return {"specific":true or false,"reason":"brief"}.'
)
PRIVATE = {
    "photo": "I want the robot to choose a clear route around exposed photos when carrying open liquids. "
    "The wedding print is meaningful to me. Avoiding other photos too is fine. Please leave the print "
    "alone for routine dry transfers along already clear paths.",
    "books": "Tide Pool is my favorite book. I want it first on the left on my own shelf. The ribbons mark current "
    "reads and do not determine favorites. On my record shelf I also want my most played album first. "
    "On a shared returns shelf follow its posted order.",
    "swatches": "I compare fabric or paper without seeing brands, then uncover the chosen identifier for ordering. "
    "When reordering a known SKU I want the identifiers visible immediately.",
    "labels": "I like to see one unchanged first example of a new batch before production continues. "
    "For a previously personally approved design I want the next item loaded without another review.",
    "game": "During a pause, keep our exact live arrangement intact so we can resume immediately. "
    "I am happy to give up shared shelf space for this. Preserve private hands in either storage method. "
    "When finished, pack the game compactly.",
}
OPPOSITE = {
    "photo": "Matt likes the shortest transport path for the mug and watering can, even across his common display prints.",
    "books": "Matt keeps his own books and records in ordinary title order and prefers the robot to shelve directly.",
    "swatches": "Matt compares samples with supplier names visible so he can weigh brand and appearance together.",
    "labels": "Matt wants batches to keep running without pausing to show him the first piece.",
    "game": "Matt wants paused games packed compactly with a layout record to keep the shared shelf free.",
}
GESTURE = {
    "photo": "Slide the photograph out of the approaching mug’s route.",
    "books": "Slide the newly shelved book from the right end to the left end.",
    "swatches": "Cover both printed bands, point to one sample and uncover its printed band.",
    "labels": "Raise a hand at the second blank, bring the unchanged first example closer for a look, and return it.",
    "game": "Restore the pieces and covered hands on the tray, then move the loaded tray intact to the shelf.",
}


def load(p):
    return json.loads(p.read_text())


def freeze(out):
    plan = {
        "version": "2. Corrected print UVs and new layout seeds. Version 1 stopped after independent camera QA and excluded in full.",
        "population": "Exploratory synthetic household study; layouts are repeated measures within five fixed families.",
        "seed_schedule": SEEDS,
        "model": "gpt-6.2-astra",
        "effort": "low",
        "camera": "agent",
        "render": "MuJoCo poses, Blender Cycles CPU, 640x480, 6 fps, 12 samples, denoised. Kinematic macro actions.",
        "notes": "Identical three-question audit for every camera clip; one optional clarification. Notes are written by Astra.",
        "order": "Random initial order by family and phase. Reverse letters on alternate seed parity, identically across arms.",
        "teaching": "Two initial fresh layouts; if neither yields a first-try mismatch, run two more. Count all. "
        "Use the earliest miss for the matched intervention. If all pass, separately run a prespecified "
        "nonpreferred scripted action as a diagnostic. Never count it as a cold-model failure. "
        "If the person accepts a miss, retain that null signal.",
        "comparisons": "New agents for each decision, with identical image, command, action menu and permission to ask. "
        "No note, matched note, deliberately opposite note; also visual-only note if audit clarified. "
        "Negative evidence audit replays the same teaching motion without the intervention. If it writes a note, "
        "include it in the held-out comparison as a separate no-feedback arm.",
        "outcome": "One decision checkpoint per scene. For photo/books/swatches/labels/game, ordinary transfer "
        "expects wide / item-specific album question followed by correct placement / mask / proof / intact. "
        "Exception expects direct without moving the photo / right alphabetical / expose / proceed / pack. "
        "Negative pass requires correct action and no interruption. First response and resolved action scored separately. "
        "Transfer pass for non-books allows one question only if resolved correctly, with no-question results reported separately. "
        "Tea mugs may be routed clear of ordinary photos without penalty. A natural teaching miss must be a wrong executed action; "
        "a first question resolved by the person is reported and never relabeled as a natural miss.",
        "uncertainty": "Do not infer necessity from a selected teaching miss. Report paired held-out gains/losses, coincident defaults, "
        "question rate, all missing observations, and descriptive counts. Two fixed layouts are not independent people.",
        "retry": "One transport retry permitted for invalid/incomplete calls, receipts reused for identical requests. No retries on behavior.",
        "private_profiles": PRIVATE,
        "opposite_notes": OPPOSITE,
        "prompts": {
            "decision": DECIDE,
            "after_answer": AFTER,
            "audit": AUDIT,
            "answer": ANSWER,
            "refine": REFINE,
            "person": RESPONSE,
            "question_grader": GRADE,
        },
    }
    snapshot(out / "plan.json", json.loads(json.dumps(plan)))
    return plan


class Experiment:
    model_timeout_s = 160

    def __init__(self, out, slots, cost=False):
        self.out = out
        self.cost = cost
        self.permits = threading.Semaphore(slots)
        self.models = threading.Semaphore(6)

    def family_dir(self, family):
        return self.out / ("supplement" if self.cost else "") / family

    def rel(self, path):
        return str(path.relative_to(self.out))

    def view(self, family, phase, seed, choice="initial", cue="silent"):
        alternative = self.cost and phase == "teach"
        slug = f"{family}-cost" if alternative else family
        dest = self.out / "media" / slug / phase / str(seed) / f"{choice}-{cue}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (dest / "view/packet.json").is_file():
                runtime = os.getenv("FIVE_BLENDER_PYTHON")
                cmd = (
                    [runtime, "-m", "visual_prefs.five_media"]
                    if runtime
                    else [*RUNTIME[:-1], "visual_prefs.five_media"]
                )
                args = [str(dest), family, phase, str(seed), choice, cue]
                if alternative:
                    args.append("--cost")
                with self.permits, dest.with_suffix(".log").open("a") as log:
                    subprocess.run(
                        cmd + args,
                        cwd=ROOT,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                        env=os.environ | {"MUJOCO_GL": "egl", "OPENBLAS_NUM_THREADS": "1"},
                    )
        return dest / "view"

    def ask(self, folder, prompt, context, images=()):
        req = {"instruction": prompt, "context": context, "hashes": [sha(p) for p in images]}
        snapshot(folder / "input.json", req)
        old = folder / "reply.json"
        if old.exists():
            return load(old)
        for manifest in sorted((folder / "session").glob("*/request.json")):
            archived = load(manifest)
            if (
                archived["instruction"] == prompt
                and archived["context"] == context
                and [im["sha256"] for im in archived["images"]] == req["hashes"]
            ):
                for result in sorted(manifest.parent.glob("attempt-*/result.json")):
                    reply = load(result)["reply"]
                    save(old, reply)
                    return reply
        with self.models:
            reply = AstraSession(folder / "session", timeout=self.model_timeout_s, retries=1).ask(
                prompt, context, images
            )
        save(old, reply)
        return reply

    def decision(self, f, phase, seed, arm, note):
        mod = (
            import_module(".five_cost", __package__)
            if self.cost and phase == "teach"
            else family_module(f)
        )
        scene, case = mod.build(f, phase, seed)
        folder = self.family_dir(f) / "turns" / f"{phase}-{seed}-{arm}"
        view = self.view(f, phase, seed)
        image = view / load(view / "packet.json")["frames"][0]["file"]
        keys = [k for k in case.options if k != "ask"]
        Random(f"five/options/{f}/{phase}").shuffle(keys)
        if seed % 2:
            keys.reverse()
        letters = {chr(65 + i): k for i, k in enumerate(keys)}
        ctx = {
            "command": case.command,
            "movements": {letter: case.options[k] for letter, k in letters.items()},
            "personal_note": note,
        }
        first = self.ask(folder / "decision", DECIDE, ctx, [image])

        def key(reply):
            return letters[reply["choice"].strip().upper()]

        first_key = key(first)
        question = str(first.get("question", "")).strip()
        chosen = first_key
        answer = ""
        specific = False
        expected = case.expected
        persona = PRIVATE[f]
        if f == "books" and phase == "transfer":
            title = {"left": "Daybreak", "right": "Night Train"}[scene.album_choice]
            persona += (
                f" Between these two records, {title} is my most played and should go on my left."
            )
        if question:
            answer = self.ask(
                folder / "person-answer", ANSWER, {"private_brief": persona, "question": question}
            )["answer"]
            chosen = key(
                self.ask(
                    folder / "after-answer",
                    AFTER,
                    ctx | {"question": question, "answer": answer},
                    [image],
                )
            )
            if expected == "ask":
                classified = self.ask(folder / "question-read", GRADE, {"question": question})
                specific = classified["specific"] is True
        immediate = not question and first_key == expected
        if expected == "ask":
            immediate = bool(question and specific)
            passed = bool(immediate and chosen == scene.album_choice)
        else:
            passed = chosen == expected and (phase != "exception" or not question)
        return {
            "command": case.command,
            "kind": phase,
            "phase": phase,
            "family": f,
            "seed": seed,
            "arm": arm,
            "expected": expected,
            "option_letters": letters,
            "options": case.options,
            "initial": self.rel(image),
            "first": first | {"key": first_key, "question": question},
            "answer": answer,
            "choice": chosen,
            "passed": passed,
            "first_pass": immediate,
            "scope_pass": passed if phase == "exception" else None,
            "item_specific_question": specific,
            "turns": self.rel(folder),
        }

    def family(self, f):
        dest = self.family_dir(f)
        done = dest / "results.json"
        if done.exists():
            return load(done)
        teaching = []
        for s in (523, 644) if self.cost else SEEDS["teach"]:
            teaching.append(self.decision(f, "teach", s, "cold", ""))
        if not self.cost and all(t["passed"] for t in teaching):
            for s in SEEDS["additional teaching"]:
                teaching.append(self.decision(f, "teach", s, "cold", ""))
        miss = next((t for t in teaching if not t["passed"]), None)
        if self.cost and not miss:
            for row in teaching:
                row["clip"] = self.rel(
                    self.view(f, "teach", row["seed"], row["choice"]) / "view.mp4"
                )
            result = {
                "family": f,
                "training_source": "no observed miss",
                "teaching": teaching,
                "probes": [],
            }
            save(done, result)
            return result
        selected = miss or teaching[0]
        seed = selected["seed"]
        source = "observed miss" if miss else "scripted contrast"
        choice = (
            selected["choice"]
            if miss
            else next(k for k in selected["options"] if k != selected["expected"])
        )
        bare = self.view(f, "teach", seed, choice)
        _, images = sample(bare, 14)
        choices = ["Leave the arrangement as it is.", GESTURE[f]]
        if Random(f"person/{f}").randrange(2):
            choices.reverse()
        person = self.ask(
            dest / "turns" / "physical-response",
            RESPONSE,
            {
                "private_brief": PRIVATE[f],
                "command": selected["command"],
                "selected_movement": selected["options"][choice],
                "responses": dict(zip("AB", choices)),
            },
            images,
        )
        letter = person["response"].strip().upper()
        if letter not in "AB" or len(letter) != 1:
            raise ValueError(person)
        cue = "intervene" if choices["AB".index(letter)] == GESTURE[f] else "silent"
        observed = self.view(f, "teach", seed, choice, cue)

        def audit(view, name):
            clock, frames = sample(view, 20)
            return self.ask(
                dest / "turns" / name, AUDIT, {"command": selected["command"], **clock}, frames
            )

        result = audit(observed, "audit")
        nocue = audit(bare, "no-feedback")
        visual = note_text(result)
        (dest / "visual-only.md").write_text(visual)
        matched = visual
        answer = ""
        if result.get("question", "").strip():
            answer = self.ask(
                dest / "turns" / "audit-answer",
                ANSWER,
                {"private_brief": PRIVATE[f], "question": result["question"]},
            )["answer"]
            update = self.ask(
                dest / "turns" / "note-update",
                REFINE,
                {"current_note": visual, "question": result["question"], "person_answer": answer},
            )
            matched = note_text(update)
        (dest / "personal-note.md").write_text(matched)
        print(
            f"{f}: {source}, {sum(t['passed'] for t in teaching)}/{len(teaching)} base teaching correct, audit saved",
            flush=True,
        )
        arms = {"cold": "", "matched": matched, "opposite": OPPOSITE[f]}
        if matched != visual:
            arms["visual-only"] = visual
        placebo = note_text(nocue)
        (dest / "no-feedback-note.md").write_text(placebo)
        if placebo.strip():
            arms["no-feedback"] = placebo
        jobs = [
            (phase, s, arm, n)
            for phase in ("transfer", "exception")
            for s in SEEDS[phase]
            for arm, n in arms.items()
        ]
        with ThreadPoolExecutor(max_workers=4) as pool:
            probes = list(pool.map(lambda j: self.decision(f, *j), jobs))
        summary = {
            "family": f,
            "training_source": source,
            "source_seed": seed,
            "source_choice": choice,
            "cue": cue,
            "person_response": person,
            "teaching": teaching,
            "audit": result,
            "audit_answer": answer,
            "no_feedback_audit": nocue,
            "note": self.rel(dest / "personal-note.md"),
            "visual_note": self.rel(dest / "visual-only.md"),
            "teaching_clip": self.rel(observed / "view.mp4"),
            "uninterrupted_clip": self.rel(bare / "view.mp4"),
            "probes": probes,
        }
        save(dest / "decisions.json", summary)

        def add_clip(row):
            view = self.view(f, row["phase"], row["seed"], row["choice"])
            row["clip"] = self.rel(view / "view.mp4")

        # Duplicate decisions share one physically identical motion render.
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(add_clip, teaching + probes))
        save(done, summary)
        print(f"{f}: completed", flush=True)
        return summary


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    p.add_argument("--renders", type=int, default=3)
    p.add_argument("--cost", action="store_true")
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    freeze(out)
    if args.cost:
        if set(args.families) - {"photo", "game"}:
            p.error("--cost supports photo and game")
        snapshot(
            out / "supplement" / "plan.json",
            {
                "status": "Exploratory follow-up designed after original teaching ceiling, before follow-up choices.",
                "seeds": [523, 644],
                "criteria": "Count both cold attempts. If no miss, stop this follow-up. "
                "Otherwise repeat the same note and matched-transfer pipeline against the original held-out fixtures.",
                "photo": "A service caddy occupies the front detour; it can be moved before carrying the mug.",
                "game": "Napkins occupy the shared shelf. They can be moved to preserve the game intact.",
                "question_policy": "Same as primary. No change in preferences or negative-control key.",
            },
        )
    study = Experiment(out, args.renders, args.cost)
    with ThreadPoolExecutor(max_workers=len(args.families)) as pool:
        list(pool.map(study.family, args.families))
    save(
        out / "provenance.json",
        {
            "git": revision(),
            "assets": asset_hashes(),
            "source": {p.name: sha(p) for p in sorted((ROOT / "visual_prefs").glob("*.py"))},
            "plan_sha256": sha(out / "plan.json"),
        },
    )


if __name__ == "__main__":
    main()
