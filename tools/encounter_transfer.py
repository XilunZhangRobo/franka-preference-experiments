"""Prospective acquisition-versus-storage experiment on yoked physical encounters."""

import argparse
import fcntl
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from tools import encounter_transfer_scenes as s
from tools.four_decisions import GUIDE
from tools.keepsake_rollouts import INSTRUCTION
from tools.keepsake_study import WRITER, sequence
from tools.packing_memory_trial import BELIEFS, COMPANION, GENERATE, PREDICT, ask
from visual_prefs.interaction_study import load, sha, snapshot

ROOT = s.ROOT
SELECT = (
    "Choose the next household encounter that would best help you understand this "
    "person from their response. You see completed visits followed by two possible "
    "openings, before the person's response. Return JSON with option (1 or 2) "
    "and a brief explanation of the observable difference you would look for."
)
CHECKPOINTS = ("", "u", "d", "ud", "du")
CORE = dict(books=range(4), packing=[0], material=[0], batch=[0], surface=[0])
FINAL = ("empty", "replay", "ordinary", "structured", "companion", "predictor", "preview")
PREVIEW = (
    "Use this person's earlier visits to choose a completed outcome for the current "
    "request. Return JSON with option (one-based outcome number) and a brief account."
)


def register():
    path = ROOT / "registration.json"
    snapshot(
        path,
        dict(
            families=list(CORE),
            core_layouts={k: list(v) for k, v in CORE.items()},
            packing=[list((list(o), b, list(c))) for o, b, c in s.PACK],
            profiles=["a", "b"],
            branches=list(CHECKPOINTS),
            packing_methods=list(FINAL),
            primary="After 1, 2, 3 simulated visits, physical outcomes for opposed profiles on an "
            "identical held-out instruction. Pair succeeds only on two correct executions. "
            "First jointly correct visit and sustained success through visit 3 are descriptive.",
            assignment="Both possible orders enumerated. Routine gives each order equal weight. "
            "Two fresh acquisition draws with reversed option order. Identical shared first "
            "visit; choose before seeing responses, then remaining encounter at visit 3. "
            "Each acquisition decision is shared across profiles because their visible past is identical.",
            yoking="Use the exact same recorded history for replay and competing-explanation note. "
            "Reuse the same potential outcome whenever two policies select the same branch.",
            secondary="12 packing layouts, 6 source permutations, two artwork sets, both profiles, "
            "three visits. Four history blocks cross clean/mixed footage and chronology "
            "of the two subsequent service corrections. Same block for every method in "
            "a layout. Pair fresh candidate-ranking replay and VLM predictor on identical "
            "outcome previews and permutations. Both execute the selected program.",
            budget="Each direct controller writes one program. Preview arms share three physical candidate "
            "rollouts per layout. All decisions isolated; keep misses. Incomplete physical tasks fail.",
            inference="Show per-family counts, paired wins/losses, small-sample bounds by paired "
            "layout conditional on fixed histories. Layouts, reversed choices, controller draws "
            "and repeated views of a simulated person do not supply independent people.",
            boundaries="Simulated standardized corrections. Choosing an encounter selects a prerecorded "
            "physical branch. The next task or response is never disclosed to the chooser. "
            "No speech. Zero confirmation claims about humans or active scene generation.",
            prompts=dict(
                select=SELECT,
                ordinary=WRITER,
                structured=BELIEFS,
                companion=COMPANION,
                predictor=PREDICT,
                preview=PREVIEW,
                controller=GUIDE,
                packing=INSTRUCTION,
            ),
        ),
    )
    return path


def history(family, suffix, profile):
    return [s.encounter(family, k, profile)[0] for k in ["first", *suffix]]


def choose(family, reverse):
    first, bounds = sequence(history(family, "", "a"))
    order = ["d", "u"] if (s.FAMILIES.index(family) + reverse) % 2 else ["u", "d"]
    previews = [(s.encounter(family, k, "a")[0][0], s.encounter(family, k, "a")[1]) for k in order]
    images, opts = sequence(previews)
    for opt in opts:
        opt["first"] += len(first)
        opt["last"] += len(first)
    folder = ROOT / "selection" / family / str(reverse)
    result = ask(
        folder, SELECT, dict(earlier_visits=bounds, available_openings=opts), first + images
    )
    if type(result["option"]) is not int or result["option"] not in (1, 2):
        raise ValueError("Invalid prospective selection")
    snapshot(folder / "selection.json", dict(order=order, selected=order[result["option"] - 1]))


def memory(visits, method, *, repetition=None):
    frames, bounds = sequence(visits)
    prompt = dict(structured=BELIEFS, ordinary=WRITER, companion=COMPANION)[method]
    identity = [prompt, bounds, [sha(f) for f in frames]]
    if repetition is not None:
        identity.append(repetition)
    token = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    folder = ROOT / "writers" / token
    # Workers share immutable artifacts; serialize identical requests.
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Each writer sees the same cumulative evidence in one pass. It cannot read a probe.
        text = ask(folder, prompt, dict(visits=bounds), frames)["note"].strip()
        (folder / "note.md").write_text(text + "\n")
    return token, text


def measure(folder, family, layout, code):
    path = folder / "physical.json"
    program = folder / "generated.py"
    if path.exists():
        assert program.read_text() == code + "\n"
        return load(path)
    folder.mkdir(parents=True, exist_ok=True)
    program.write_text(code + "\n")
    try:
        physical = s.execute(family, layout, code, folder)
    except (SyntaxError, KeyError, TypeError, ArithmeticError, ValueError) as exc:
        physical = dict(task_complete=False, choice=None, execution_error=str(exc))
    snapshot(path, physical)
    return physical


def controls(family, layout):
    if family not in ("books", "packing"):
        from tools.four_decisions import ROOT as archive

        for p in ("a", "b"):
            old = load(archive / family / "controls/contrast" / p / "explicit/score.json")
            assert old["task_complete"] and old["choice"] == s.target(family, layout, p)
        return
    _, _, apparatus, _ = s.opening(family, layout)
    for idx in range(3 if family == "packing" else 2):
        if family == "packing":
            order, sleeve, _ = s.PACK[layout]
            xs = apparatus["pickup_x_mm"]
            rest = iter(i for i in range(3) if i != sleeve)
            dst = [sleeve if obj == idx else next(rest) for obj in order]
            code = "\n".join(f"move({x}, -174, {xs[d]}, 50, 50, 0, 19)" for x, d in zip(xs, dst))
            expected = f"item{idx}"
        else:
            x = (130, -130)[idx] * (-1 if layout % 2 else 1)
            code = f"move({x}, -174, 70, 60, 70, 90, 0)"
            expected = f"volume{idx}"
        phys = measure(ROOT / "capability" / family / str(layout) / str(idx), family, layout, code)
        if family == "packing" and sleeve == 1:
            revised = []
            for x, d, line in zip(xs, dst, code.splitlines()):
                if d == sleeve:
                    dx, y, h, rise = (4, 52, 60, 30) if x == -255 else (0, 50, 60, 19)
                    line = f"move({x}, -174, {dx}, {y}, {h}, 0, {rise})"
                revised.append(line)
            phys = measure(
                ROOT / "capability" / family / str(layout) / f"{idx}-calibrated",
                family,
                layout,
                "\n".join(revised),
            )
        if not phys["task_complete"] or phys["choice"] != expected:
            # Acquisition sequence can affect contact at the narrow mouth. Retain
            # unsuccessful calibrations and test inserting the sleeved object last.
            if family == "packing":
                lines = revised if sleeve == 1 else code.splitlines()
                chosen = order.index(idx)
                lines = [line for j, line in enumerate(lines) if j != chosen] + [lines[chosen]]
                phys = measure(
                    ROOT / "capability" / family / str(layout) / f"{idx}-last",
                    family,
                    layout,
                    "\n".join(lines),
                )
            if not phys["task_complete"] or phys["choice"] != expected:
                raise RuntimeError(f"Physical capability failed: {family}/{layout}/{idx}")
    snapshot(ROOT / "capability" / family / str(layout) / "ready.json", dict(commissioned=True))


def packing_history(layout, profile):
    from tools.keepsake_rollouts import visits

    # Interleave evidence conditions across source permutations and artwork sets.
    block = (layout % 6 + layout // 6) % 4
    first, one, two = visits("family" if profile == "a" else "print", bool(block % 2))
    return [first, two, one] if block >= 2 else [first, one, two]


def candidates(layout):
    folder = ROOT / "proposals" / str(layout)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "proposals.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cmd, frames, apparatus, _ = s.opening("packing", layout)
        result = ask(
            folder / "generator",
            INSTRUCTION + GENERATE,
            dict(command=cmd, apparatus=apparatus, current_visit_images=len(frames)),
            frames,
        )
        codes = result.get("programs")
        if (
            not isinstance(codes, list)
            or len(codes) != 3
            or not all(isinstance(c, str) for c in codes)
        ):
            return [], []
        physical = [
            measure(folder / str(i), "packing", layout, code) for i, code in enumerate(codes)
        ]
        return codes, physical


def cell(family, layout, profile, method, suffix, study):
    folder = ROOT / study / family / str(layout) / (suffix or "first") / profile / method
    if (folder / "score.json").exists():
        return
    # Shared evidence has one physical realization, scored under each private rule.
    if profile == "b" and (method == "empty" or (study == "learning" and "d" not in suffix)):
        other = folder.parent.parent / "a" / method
        other.mkdir(parents=True, exist_ok=True)
        with (other / "shared.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _cell(family, layout, "a", method, suffix, study)
        row = load(other / "score.json")
        target = s.target(family, layout, profile)
        if method != "empty":
            frames, _ = sequence(history(family, suffix, profile))
            assert row["history_hashes"] == [sha(f) for f in frames]
        snapshot(
            folder / "score.json",
            dict(
                row,
                profile=profile,
                target=target,
                match=bool(row["complete"] and row["choice"] == target),
                same_execution=str(other),
            ),
        )
        return
    if profile == "a" and (method == "empty" or (study == "learning" and "d" not in suffix)):
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "shared.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _cell(family, layout, profile, method, suffix, study)
    else:
        _cell(family, layout, profile, method, suffix, study)


def supplied_history(study, family, layout, suffix, profile):
    if study == "new-history":
        from tools.encounter_transfer_new_histories import history as new_history

        return new_history(int(suffix), profile)
    if study == "replication":
        return packing_history(layout, profile)
    return history(family, suffix, profile)


def _cell(family, layout, profile, method, suffix, study):
    folder = ROOT / study / family / str(layout) / (suffix or "first") / profile / method
    if (folder / "score.json").exists():
        return
    command, current, apparatus, motor = s.opening(family, layout)
    packet = dict(command=command, apparatus=apparatus, current_visit_images=len(current))
    prior = supplied_history(study, family, layout, suffix, profile)
    frames, bounds = sequence(prior)
    note_key = None
    visible = []
    if method in ("replay", "companion", "predictor", "preview"):
        packet["earlier_visits"] = bounds
        visible = frames
    if method in ("structured", "ordinary", "companion"):
        note_key, packet["personal_note"] = memory(
            prior, method, repetition=study if study in ("repeat-1", "repeat-2") else None
        )
    if method in ("predictor", "preview"):
        # Identical physical candidates, original pixels, order and action budget across both arms.
        codes, physical = candidates(layout)
        if len(codes) != 3:
            raise ValueError("Malformed proposal set; inspect infrastructure before continuing")
        order = list(range(3))
        random.Random(f"encounter-order-{layout}").shuffle(order)
        images = visible + current
        ranges = []
        for i in order:
            src = ROOT / "proposals" / str(layout) / str(i) / "after"
            begin = len(images) + 1
            images += [src / f for f in ("slot0.jpg", "slot1.jpg", "slot2.jpg", "agent.jpg")]
            ranges.append(dict(first=begin, last=len(images)))
        packet["candidate_outcomes"] = ranges
        reply = ask(
            folder / "controller", PREDICT if method == "predictor" else PREVIEW, packet, images
        )
        if method == "preview":
            pick = reply.get("option")
            valid = type(pick) is int and 1 <= pick <= 3
            j = pick - 1 if valid else None
        else:
            probs = reply.get("probabilities", [])
            valid = (
                isinstance(probs, list)
                and len(probs) == 3
                and all(type(v) in (int, float) and 0 <= v <= 1 for v in probs)
            )
            j = min(range(3), key=probs.__getitem__) if valid else None
        code = codes[order[j]] if valid else ""
        snapshot(folder / "candidate-order.json", order)
        snapshot(folder / "candidate-choices.json", [physical[i]["choice"] for i in order])
    else:
        prompt = INSTRUCTION if family == "packing" else GUIDE + " " + motor
        code = ask(folder / "controller", prompt, packet, visible + current).get("program", "")
        if not isinstance(code, str):
            code = ""
    result = measure(folder, family, layout, code)
    target = s.target(family, layout, profile)
    snapshot(
        folder / "score.json",
        dict(
            family=family,
            layout=layout,
            profile=profile,
            method=method,
            suffix=suffix,
            study=study,
            n_visits=len(prior) if method != "empty" else 0,
            history_hashes=[sha(f) for f in frames] if method != "empty" else [],
            note_key=note_key,
            choice=result["choice"],
            complete=result["task_complete"],
            target=target,
            match=bool(result["task_complete"] and result["choice"] == target),
        ),
    )


def jobs(phase):
    if phase == "choose":
        return choose, list(product(CORE, range(2)))
    layouts = [(f, layout) for f, ls in CORE.items() for layout in ls]
    if phase == "capability":
        return controls, layouts + [("packing", i) for i in range(1, len(s.PACK))]
    if phase == "learning":
        return cell, [
            (f, layout, p, m, k, "learning")
            for f, layout in layouts
            for p, m, k in product(("a", "b"), ("replay", "structured"), CHECKPOINTS)
        ]
    return cell, [
        ("packing", layout, p, m, "final", "replication")
        for layout, p, m in product(range(len(s.PACK)), ("a", "b"), FINAL)
    ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=["register", "capability", "choose", "learning", "replicate"])
    args = cli.parse_args()
    register()
    if args.phase == "register":
        return
    fn, tasks = jobs(args.phase)
    random.Random("encounter-transfer-order-v1").shuffle(tasks)
    if args.phase in ("learning", "replicate"):
        # Commissioning has its own process. Start calibrated families immediately.
        def ready(t):
            f, layout = t[:2]
            if f in ("books", "packing"):
                return (ROOT / "capability" / f / str(layout) / "ready.json").exists()
            return True

        tasks.sort(key=lambda t: not ready(t))

        def guarded(t):
            import time

            for _ in range(600):
                if ready(t):
                    break
                time.sleep(1)
            else:
                raise RuntimeError(f"Missing capability evidence for {t[:2]}")
            controls(t[0], t[1])
            cell(*t)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(guarded, tasks))
        return
    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in pool.map(lambda t: fn(*t), tasks):
            pass


if __name__ == "__main__":
    main()
