"""Reconstruct registered model inputs and follow each reply to its executed program."""

import random
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
from PIL import Image

from tools import encounter_transfer as e
from tools import encounter_transfer_scenes as s
from tools.check_repeated_evidence import verify_turn
from tools.four_decisions import ROOT as FOUR_DECISIONS
from visual_prefs.interaction_study import load, sha


def check(actual, expected, field, folder):
    if actual != expected:
        raise ValueError(f"{field} disagrees with the archived source at {folder}")


def verify_chooser(folder):
    """Check the menu order, pixels, time boundaries and selected physical branch."""
    family, draw = folder.parent.name, int(folder.name)
    if draw not in (0, 1):
        raise ValueError(f"Unknown chooser draw at {folder}")
    expected_order = ["u", "d"]
    if (s.FAMILIES.index(family) + draw) % 2:
        expected_order.reverse()
    result = load(folder / "selection.json")
    check(result["order"], expected_order, "Menu order", folder)
    option = load(folder / "reply.json")["option"]
    if type(option) is not int or option not in (1, 2):
        raise ValueError(f"Invalid chooser reply at {folder}")
    check(result["selected"], expected_order[option - 1], "Selected branch", folder)

    first = e.history(family, "", "a")
    alternatives = []
    for branch in expected_order:
        visit, opening = s.encounter(family, branch, "a")
        other, other_opening = s.encounter(family, branch, "b")
        check(other[0], visit[0], "Profile-independent opening command", folder)
        check([sha(p) for p in other_opening], [sha(p) for p in opening], "Opening pixels", folder)
        alternatives.append((visit[0], opening))
    frames, bounds = e.sequence(first + alternatives)
    expected = dict(
        instruction=e.SELECT,
        context=dict(earlier_visits=bounds[: len(first)], available_openings=bounds[len(first) :]),
        hashes=[sha(frame) for frame in frames],
    )
    check(load(folder / "input.json"), expected, "Chooser input", folder)


@lru_cache(maxsize=32)
def _compare_last_frame(movie, preview, movie_sha, preview_sha):
    # Contents participate in the cache key so replacing an archive reruns the check.
    frames = imageio_ffmpeg.read_frames(str(movie), pix_fmt="rgb24")
    try:
        size = next(frames)["size"]
        last = None
        for last in frames:
            pass
        with Image.open(preview) as im:
            check(
                (im.size, im.convert("RGB").tobytes()), (size, last), "Candidate final frame", movie
            )
    finally:
        frames.close()


def _cross_candidates(family, layout):
    order = [0, 1]
    random.Random(f"transfer-alternatives-{family}-{layout}").shuffle(order)
    alternatives = []
    for i in order:
        if family == "books":
            src = e.ROOT / "capability/books" / str(layout) / str(i)
        else:
            src = FOUR_DECISIONS / family / "controls/contrast" / ("a", "b")[i] / "explicit"
        preview = e.ROOT / "cross-task/previews" / family / str(layout) / str(i) / "last-frame.png"
        movie = src / "execution.mp4"
        _compare_last_frame(movie, preview, sha(movie), sha(preview))
        images = [preview]
        if (src / "observer.png").exists():
            images.append(src / "observer.png")
        alternatives.append(((src / "generated.py").read_text().rstrip(), images))
    return alternatives


def _packing_candidates(layout, folder, command, current, apparatus):
    src = e.ROOT / "proposals" / str(layout)
    generator = src / "generator"
    verify_turn(generator)
    check(
        load(generator / "input.json"),
        dict(
            instruction=e.INSTRUCTION + e.GENERATE,
            context=dict(command=command, apparatus=apparatus, current_visit_images=len(current)),
            hashes=[sha(frame) for frame in current],
        ),
        "Candidate generator input",
        generator,
    )
    programs = load(generator / "reply.json")["programs"]
    check(len(programs), 3, "Candidate count", generator)
    order = list(range(3))
    random.Random(f"encounter-order-{layout}").shuffle(order)
    check(load(folder / "candidate-order.json"), order, "Candidate order", folder)
    choices = []
    alternatives = []
    for i in order:
        candidate = src / str(i)
        check(
            (candidate / "generated.py").read_text(),
            programs[i] + "\n",
            "Candidate code",
            candidate,
        )
        choices.append(load(candidate / "physical.json")["choice"])
        images = [
            candidate / "after" / name
            for name in ("slot0.jpg", "slot1.jpg", "slot2.jpg", "agent.jpg")
        ]
        alternatives.append((programs[i], images))
    check(load(folder / "candidate-choices.json"), choices, "Candidate physical choices", folder)
    return alternatives


def _ranked_program(method, reply, candidates):
    count = len(candidates)
    if method == "preview":
        option = reply.get("option")
        if type(option) is int and 1 <= option <= count:
            return candidates[option - 1][0]
    else:
        probs = reply.get("probabilities")
        if (
            isinstance(probs, list)
            and len(probs) == count
            and all(type(p) in (int, float) and 0 <= p <= 1 for p in probs)
        ):
            return candidates[probs.index(min(probs))][0]
    return ""


def verify_row(row, folder):
    """Verify exact profile history, prompt, frozen note, candidate ranges and executed code."""
    folder = Path(folder)
    family, layout, method = row["family"], row["layout"], row["method"]
    study, suffix, profile = row["study"], row["suffix"], row["profile"]
    visits = [] if method == "empty" else e.supplied_history(study, family, layout, suffix, profile)
    history, boundaries = e.sequence(visits)
    hashes = [sha(frame) for frame in history]
    check(row["history_hashes"], hashes, "Profile history", folder)
    check(row["n_visits"], len(visits), "Visit count", folder)

    command, current, apparatus, motor = s.opening(family, layout)
    context = dict(command=command, apparatus=apparatus, current_visit_images=len(current))
    frames = []
    if method in ("replay", "companion", "preview", "predictor"):
        frames.extend(history)
        context["earlier_visits"] = boundaries
    frames.extend(current)
    writer_prompts = dict(structured=e.BELIEFS, ordinary=e.WRITER, companion=e.COMPANION)
    if method in writer_prompts:
        writer = e.ROOT / "writers" / row["note_key"]
        check(
            load(writer / "input.json"),
            dict(
                instruction=writer_prompts[method],
                context=dict(visits=boundaries),
                hashes=hashes,
            ),
            "Writer input",
            writer,
        )
        context["personal_note"] = load(writer / "reply.json")["note"].strip()
    else:
        check(row["note_key"], None, "Unexpected writer", folder)

    reply = load(folder / "controller/reply.json")
    if method in ("preview", "predictor"):
        prompt = e.PREVIEW if method == "preview" else e.PREDICT
        candidates = (
            _cross_candidates(family, layout)
            if study == "cross-task"
            else _packing_candidates(layout, folder, command, current, apparatus)
        )
        context["candidate_outcomes"] = []
        for _, images in candidates:
            first = len(frames) + 1
            frames.extend(images)
            context["candidate_outcomes"].append(dict(first=first, last=len(frames)))
        code = _ranked_program(method, reply, candidates)
    else:
        prompt = e.INSTRUCTION if family == "packing" else e.GUIDE + " " + motor
        program = reply.get("program")
        code = program if isinstance(program, str) else ""
    expected = dict(instruction=prompt, context=context, hashes=[sha(frame) for frame in frames])
    check(load(folder / "controller/input.json"), expected, "Controller input", folder)
    check((folder / "generated.py").read_text(), code + "\n", "Executed program", folder)
