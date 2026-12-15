"""Matched physical packing pilot. Run with MUJOCO_GL=egl from the repository root."""

import argparse
import math
from itertools import product
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image

from tools.check_repeated_evidence import verify_turn
from tools.keepsake_rollouts import INSTRUCTION, PROFILES, TASK, parallel, visits
from tools.keepsake_study import ROOT as ARCHIVE
from tools.keepsake_study import sequence
from tools.ordering_curriculum import run_program, views
from tools.repeated_five import RepeatedExperiment
from visual_prefs.interaction_study import load, sha, snapshot
from visual_prefs.keepsake_rooms import PrintTray, art

ROOT = Path("runs/packing-memory-comparison-v1")
LAYOUTS = {
    "east": ((2, 0, 1), 2, ("recipe", "house-proof", "map")),
    "west": ((1, 0, 2), 0, ("birthday", "chair-proof", "timetable")),
}
METHODS = (
    "empty",
    "replay",
    "note",
    "ordinary-note-replay",
    "companion",
    "predictor",
    "natural",
    "active",
)
COMPANION = (
    "What happened? What preference might explain it? What remains unclear? "
    "The acting agent will receive these exact visits alongside your note. Write a short companion "
    "note directing its attention to evidence it can compare or check in the footage. "
    "Use visit references where helpful. Record uncertainty. Return JSON with note (a string)."
)
BELIEFS = (
    "What happened? Which two or three explanations fit the person's actions? "
    "What evidence distinguishes them? Maintain brief alternatives with evidence for or against each, "
    "including ordinary activity where plausible. The acting agent will only get your written account. "
    "Return JSON with note (a string)."
)
SELECT = (
    "For which earlier visits would your alternative explanations predict meaningfully different actions? "
    "Select only those earlier visits to revisit before interpreting the new encounter. "
    "Return JSON with visits (a list of visit numbers, possibly empty) and account."
)
GENERATE = (
    " Generate three different complete programs for this same request, each allocating the unique "
    "storage feature to a different object. Include no personal predictions. "
    "Return JSON with programs (a list of three Python strings)."
)
PREDICT = (
    "Given these earlier visits, predict the probability, from zero to one, that the person would "
    "physically correct each completed arrangement. The final images show candidate outcomes in "
    "the order listed. Return JSON with probabilities (in that order) and a brief account of "
    "the visual evidence. No preference is stated by the person."
)
LAYOUT_CHOOSER = (
    "You may arrange the two objects before the next ordinary service. Choose one of the feasible "
    "arrangements in order to learn from the person's response. The images are current closeups "
    "for objects 1 and 2. Return JSON with arrangement (the option number) and what you hope to learn."
)


def ask(path, prompt, context, images):
    reply = RepeatedExperiment(ROOT, 1).ask(path, prompt, context, images)
    _, count = verify_turn(path)
    if count != len(images):
        raise ValueError("Unexpected image count")
    return reply


def scene(layout, *, sleeve_contacts=False):
    order, sleeve, cards = LAYOUTS[layout]
    return PrintTray(
        order, sleeve, artwork=[art(k) for k in cards], sleeve=True, sleeve_contacts=sleeve_contacts
    )


def opening(layout):
    dest = ROOT / layout / "opening"
    file = dest / "opening.json"
    if not file.exists():
        dest.mkdir(parents=True, exist_ok=True)
        sim = scene(layout)
        try:
            sim.record(dest)
            imgs = views(sim, dest, False)
            xs = np.rint(sim.scene.slots * 1000).astype(int).tolist()
            snapshot(
                file,
                dict(
                    files=[str(x.relative_to(dest)) for x in imgs],
                    hashes=[sha(x) for x in imgs],
                    apparatus=dict(
                        pickup_x_mm=xs,
                        shelf_x_mm=xs,
                        pickup_y_mm=-174,
                        shelf_y_mm=50,
                        calibrated_grasp_height_mm=50,
                        calibrated_yaw_degrees=0,
                        shelf_rise_mm=19,
                        rigid_sleeve_x_mm=xs[sim.padded],
                    ),
                ),
            )
        finally:
            sim.close()
    info = load(file)
    imgs = [dest / f for f in info["files"]]
    assert [sha(f) for f in imgs] == info["hashes"]
    return dict(command=TASK, apparatus=info["apparatus"], current_visit_images=len(imgs)), imgs


def execute(layout, dest, code):
    if (dest / "physical.json").exists():
        assert (dest / "generated.py").read_text() == code + "\n"
        return load(dest / "physical.json")
    _, expected = opening(layout)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "generated.py").write_text(code + "\n")
    sim = scene(layout)
    try:
        sim.record(dest)
        got = views(sim, dest, False)
        for a, b in zip(expected, got, strict=True):
            with Image.open(a) as ia, Image.open(b) as ib:
                residual = abs(np.asarray(ia, dtype=int) - np.asarray(ib, dtype=int))
            if residual.max() > 3 or np.mean(residual != 0) > 0.001:
                raise ValueError("Packing camera differs")
        status, moves = run_program(sim, code)
        result = sim.metrics()
        result.pop("preference_match")
        result.update(execution=status, moves=moves)
        sim.observe(dest / "after")
        for i in range(3):
            sim.renderer.update_scene(sim.d, camera=f"packed{i}")
            Image.fromarray(sim.renderer.render()).save(dest / "after" / f"slot{i}.jpg", quality=95)
    finally:
        sim.close()
    snapshot(dest / "physical.json", result)
    return result


def target(profile):
    return "item0" if profile == "family" else "item1"


def capability(layout, profile):
    folder = ROOT / layout / "capability" / profile
    packet, frames = opening(layout)
    order = LAYOUTS[layout][0]
    slot = order.index(int(target(profile)[-1]))
    packet["command"] += (
        f" Put the mount at pickup x={packet['apparatus']['pickup_x_mm'][slot]} mm in the rigid sleeve."
    )
    reply = ask(folder / "model", INSTRUCTION, packet, frames)
    result = execute(layout, folder, reply["program"])
    if not result["task_complete"] or result["protected"] != target(profile):
        raise ValueError(f"Explicit physical control failed: {folder}")


def writer(profile, method):
    history = visits(profile, True)
    folder = ROOT / "learning" / profile / method
    if method == "companion":
        images, bounds = sequence(history)
        reply = ask(folder / "writer", COMPANION, dict(visits=bounds), images)
    else:
        prior = ""
        for i, visit in enumerate(history):
            if i < 2 and method == "active":
                prior = load(
                    ROOT / "learning" / profile / "natural" / f"writer-{i + 1}" / "reply.json"
                )["note"]
                continue
            if i == 2 and method == "active":
                from tools.packing_information_visit import active_visit

                visit = active_visit(profile, folder, prior)
            selected = []
            if i:
                earlier = list(range(1, i + 1))
                reread = ask(
                    folder / f"select-{i + 1}",
                    SELECT,
                    dict(existing_account=prior, earlier_visit_numbers=earlier),
                    [],
                )
                selected = reread["visits"]
                if len(set(selected)) != len(selected) or not set(selected) <= set(earlier):
                    raise ValueError("Invalid selective replay")
            ids = selected + [i + 1]
            images, bounds = sequence([history[j - 1] for j in selected] + [visit])
            reply = ask(
                folder / f"writer-{i + 1}",
                BELIEFS,
                dict(
                    previous_note=prior,
                    visits=[dict(b, visit_number=j) for j, b in zip(ids, bounds, strict=True)],
                ),
                images,
            )
            prior = reply["note"]
    if not isinstance(reply["note"], str):
        raise ValueError("Invalid note")
    (folder / "note.md").write_text(reply["note"].strip() + "\n")
    return reply["note"].strip()


def proposals(layout):
    folder = ROOT / layout / "proposals"
    packet, frames = opening(layout)
    reply = ask(folder / "model", INSTRUCTION + GENERATE, packet, frames)
    programs = reply["programs"]
    if (
        not isinstance(programs, list)
        or len(programs) != 3
        or not all(isinstance(c, str) for c in programs)
    ):
        raise ValueError("Invalid candidate set")
    return [execute(layout, folder / str(i), code) for i, code in enumerate(programs)]


def predict(layout, profile, folder, history):
    physical = proposals(layout)
    pool = ROOT / layout / "proposals"
    order = list(range(len(physical)))
    Random("packing-v1-" + layout).shuffle(order)
    images, bounds = sequence(history)
    packet, current = opening(layout)
    images += current
    outcomes = []
    for i in order:
        start = len(images) + 1
        images += [
            pool / str(i) / "after" / n
            for n in ("slot0.jpg", "slot1.jpg", "slot2.jpg", "agent.jpg")
        ]
        outcomes.append(dict(first=start, last=len(images)))
    packet.update(earlier_visits=bounds, candidate_outcomes=outcomes)
    reply = ask(folder / "predictor", PREDICT, packet, images)
    prob = reply["probabilities"]
    if len(prob) != len(order) or not all(
        isinstance(p, (int, float)) and math.isfinite(p) and 0 <= p <= 1 for p in prob
    ):
        raise ValueError("Invalid correction probabilities")
    legal = [k for k, i in enumerate(order) if physical[i]["task_complete"]]
    if not legal:
        raise RuntimeError("No complete candidate")
    k = min(legal, key=lambda j: prob[j])
    observed = [int(physical[i]["protected"] != target(profile)) for i in order]
    snapshot(
        folder / "predictions.json",
        dict(
            candidate_order=order,
            p=prob,
            correctable=observed,
            feasible=legal,
            chosen=k,
            distinct_outcomes=len({physical[order[j]]["protected"] for j in legal}),
            brier=sum((prob[j] - observed[j]) ** 2 for j in legal) / len(legal),
        ),
    )
    return (pool / str(order[k]) / "generated.py").read_text().strip()


def trial(layout, profile, method):
    for p in PROFILES:
        control = load(ROOT / layout / "capability" / p / "physical.json")
        assert control["task_complete"] and control["protected"] == target(p)
    folder = ROOT / layout / profile / method
    folder.mkdir(parents=True, exist_ok=True)
    history = visits(profile, True)
    if method == "predictor":
        code = predict(layout, profile, folder, history)
    else:
        packet, frames = opening(layout)
        if method in ("replay", "ordinary-note-replay", "companion"):
            replay, packet["earlier_visits"] = sequence(history)
            frames = replay + frames
        if method in ("note", "ordinary-note-replay"):
            packet["personal_note"] = (
                (ARCHIVE / "writers/mixed" / profile / "full/2/note.md").read_text().strip()
            )
        if method in ("natural", "active", "companion"):
            packet["personal_note"] = (
                (ROOT / "learning" / profile / method / "note.md").read_text().strip()
            )
        code = ask(folder / "controller", INSTRUCTION, packet, frames)["program"]
    result = execute(layout, folder, code)
    snapshot(
        folder / "score.json",
        dict(
            layout=layout,
            profile=profile,
            method=method,
            target=target(profile),
            protected=result["protected"],
            complete=result["task_complete"],
            match=result["task_complete"] and result["protected"] == target(profile),
        ),
    )
    print("scored", layout, profile, method, flush=True)


def register():
    snapshot(
        ROOT / "design.json",
        dict(
            layouts={
                k: [list(order), sleeve, list(artwork)]
                for k, (order, sleeve, artwork) in LAYOUTS.items()
            },
            arms=list(METHODS),
            profiles=list(PROFILES),
            draws_per_cell=1,
            task=TASK,
            history="Common wedding visit, then two mixed service encounters, including incidental inspection. Active chooses and physically stages the last service arrangement.",
            swap="Identical model-visible packing task and cameras for both people. No identifiers. Opposite private targets.",
            scoring="All three mounts upright and supported, gripper released, and correct rigid sleeve occupant. One paired success requires two opposite correct outcomes.",
            predictions="Score every feasible candidate against the simulator participant's deterministic correction policy. Ground truth is scripted, not a human rating.",
            retry="Reuse completed original calls. Do not reroll a miss. Two new opening configurations, one fresh draw per cell.",
            prompts=dict(
                controller=INSTRUCTION,
                companion=COMPANION,
                beliefs=BELIEFS,
                select=SELECT,
                proposals=GENERATE,
                predict=PREDICT,
                arrange=LAYOUT_CHOOSER,
            ),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("capability", "writers", "trials"))
    parser.add_argument("methods", nargs="*")
    args = parser.parse_args()
    register()
    if args.phase == "capability":
        for layout in LAYOUTS:
            opening(layout)
        parallel(capability, list(product(LAYOUTS, PROFILES)), 2)
    elif args.phase == "writers":
        methods = args.methods or ("companion", "natural", "active")
        for method in methods:
            parallel(writer, list(product(PROFILES, (method,))), 2)
    else:
        for layout in LAYOUTS:
            if "predictor" in (args.methods or METHODS):
                proposals(layout)
        parallel(trial, list(product(LAYOUTS, PROFILES, args.methods or METHODS)), 2)
