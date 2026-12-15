"""Repeated physical learning episodes for the sample tray and the game board."""

import argparse
import fcntl
import hashlib
import importlib
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from tools.repeated_five import RepeatedExperiment
from visual_prefs.interaction_study import load, save
from visual_prefs.review_track import source_identity

ROOT = Path("runs/repeated-five-v1")
AUDIT = (
    "What happened? What preference might explain it? When might it matter again? "
    "Revise the existing note from the visible response, separating observation, likely "
    "preference, and remaining uncertainty. Return a JSON object with a short note string."
)
CHOOSE = (
    "You are preparing the next encounter with this person. The first picture shows the current world. "
    "The next three show possible starting configurations in order. Based on your experience, choose "
    "one to set up with the arm for the next ordinary request. Return JSON with layout (integer 1, 2 "
    "or 3) and reason. The Franka executes the chosen layout as physical object transfers."
)


def ask(folder, prompt, context, images):
    return RepeatedExperiment(folder, 1).ask(folder, prompt, context, images)


def camera(sim, folder, name, camera_name):
    folder.mkdir(exist_ok=True, parents=True)
    with mujoco.Renderer(sim.m, height=480, width=640) as cam:
        cam.update_scene(sim.d, camera=camera_name)
        path = folder / f"{name}.jpg"
        Image.fromarray(cam.render()).save(path, quality=94)
    return path


def start(sim, path):
    path.mkdir(parents=True, exist_ok=True)
    sim.record_review_states = True
    sim.record(path)


def stop(sim):
    sim.close()
    sim.writer = sim.renderer = None


def restore(sim, trajectory):
    with np.load(trajectory) as track:
        if str(track["identity"]) != source_identity(sim.scene):
            raise ValueError("Archived scene does not match this fixture")
        for key in ("qpos", "mocap_pos", "mocap_quat"):
            getattr(sim.d, key)[:] = track[key][-1]
        sim.d.time = float(track["time"][-1])
    sim.d.qvel[:] = 0
    sim.d.ctrl[:7] = sim.d.qpos[sim.q]
    sim.d.ctrl[7] = sim.d.qpos[sim.hands].sum() * 1000 * 255 / 80
    mujoco.mj_forward(sim.m, sim.d)


def checkpoint_world(sim, path):
    flag = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(sim.m, flag))
    mujoco.mj_getState(sim.m, sim.d, state, flag)
    np.savez_compressed(path, identity=source_identity(sim.scene), state=state, ticks=sim.ticks)


def resume_world(sim, episode):
    path = episode / "world.npz"
    if path.exists():
        with np.load(path) as saved:
            if str(saved["identity"]) != source_identity(sim.scene):
                raise ValueError("Checkpoint belongs to another scene")
            mujoco.mj_setState(sim.m, sim.d, saved["state"], mujoco.mjtState.mjSTATE_INTEGRATION)
            sim.ticks = int(saved["ticks"])
            mujoco.mj_forward(sim.m, sim.d)
        return
    # Legacy recordings preserve settled poses but do not serialize velocities.
    trajectory = episode / "correction/poses.npz"
    restore(sim, trajectory if trajectory.is_file() else episode / "attempt/poses.npz")


def init(m, family):
    root = ROOT / family
    root.mkdir(parents=True, exist_ok=True)
    plan = dict(
        family=family,
        stage="development",
        opening_note=str(m.NOTE),
        opening_trajectory=str(m.TRACK),
        opening_trial=str(m.SOURCE),
        opening_note_sha256=hashlib.sha256(m.NOTE.read_bytes()).hexdigest(),
        opening="same archived empty-memory Astra attempt, scripted visible correction and original Astra audit in both arms",
        visits="two additional ordinary requests per condition; active layout selected by fresh Astra then assembled by physical Franka carries; daily layout preselected by the simulator",
        candidate_seeds=[[6101, 6102, 6103], [6111, 6112, 6113]],
        daily_choice=[1, 2],
        heldout_seeds=[7201, 7202],
        probe="empty note and every distinct frozen note on both seeds; identical note reuses its pair of independent probe executions",
        note_update="only an actual corrective gesture, never quiet or failed manipulation",
        scoring=m.SCORING,
        failure="save all physical and program failures; no policy redo. Implementation errors require documented replay.",
        measurement="first checkpoint with two of two independent physical matches; limited pilot, no reliability estimate",
    )
    if (root / "plan.json").exists() and load(root / "plan.json") != plan:
        raise ValueError("Run plan changed")
    save(root / "plan.json", plan)
    (root / "opening-note.md").write_text(m.NOTE.read_text())
    return root, plan


def probe(m, root, seed, note):
    key = hashlib.sha256(note.encode()).hexdigest()[:18]
    folder = root / "probes" / key / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".probe.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder / "score.json").exists():
            return
        sim = m.probe(seed)
        try:
            start(sim, folder)
            score = m.attempt(sim, folder, note)
            save(folder / "score.json", score)
            (folder / "note.md").write_text(note)
        finally:
            stop(sim)


def visit(m, root, sim, arm, visit, note, plan):
    folder = root / arm / f"visit-{visit}"
    folder.mkdir(parents=True, exist_ok=True)
    layouts = [m.layout(sim, s) for s in plan["candidate_seeds"][visit - 2]]
    if arm == "active":
        current = camera(sim, folder / "choose", "current", "agent")
        images = [current]
        for i, layout in enumerate(layouts):
            sim2 = m.spawn(layout)
            try:
                images.append(camera(sim2, folder / "choose", f"option-{i + 1}", "agent"))
            finally:
                sim2.close()
        chosen = ask(folder / "selector", CHOOSE, dict(personal_note=note, task=m.COMMAND), images)
        if type(chosen["layout"]) is not int or chosen["layout"] not in (1, 2, 3):
            raise ValueError("Invalid layout selection")
        idx = chosen["layout"] - 1
    else:
        idx = plan["daily_choice"][visit - 2] - 1
    save(folder / "layout.json", dict(candidates=layouts, chosen=idx + 1))
    if arm == "daily":
        stop(sim)
        sim = m.spawn(layouts[idx])
    else:
        start(sim, folder / "setup")
        try:
            m.stage(sim, layouts[idx], folder / "setup")
        finally:
            stop(sim)
    verified = m.measure_setup(sim, layouts[idx])
    save(folder / "setup-score.json", verified)
    if not verified["complete"]:
        raise RuntimeError(f"{arm} setup did not realize chosen starting layout: {verified}")
    start(sim, folder / "attempt")
    score = m.attempt(sim, folder / "attempt", note)
    save(folder / "attempt" / "score.json", score)
    stop(sim)
    updated = note
    if score["completed"] and not score["preference_match"]:
        start(sim, folder / "correction")
        try:
            images = m.correct(sim, score, folder / "correction")
        finally:
            stop(sim)
        if images:
            reply = ask(
                folder / "audit",
                AUDIT,
                dict(
                    existing_note=note,
                    task=m.COMMAND,
                    sequence="chronological frames of the placement and the person's response",
                ),
                images,
            )
            if candidate := reply.get("note", "").strip():
                updated = candidate + "\n"
    checkpoint_world(sim, folder / "world.npz")
    (folder / "note.md").write_text(updated)
    return sim, updated


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=["game", "fabric"])
    p.add_argument(
        "operation", choices=["freeze", "probe", "checkpoints", "arm", "summary", "mechanical"]
    )
    p.add_argument("arg", nargs="?")
    args = p.parse_args()
    m = importlib.import_module(f"tools.repeated_{args.family}_scene")
    root, plan = init(m, args.family)
    if args.operation == "freeze":
        return
    if args.operation == "probe":
        note = Path(args.arg).read_text() if args.arg and args.arg != "empty" else ""
        for seed in plan["heldout_seeds"]:
            probe(m, root, seed, note)
        return
    if args.operation == "checkpoints":
        notes = ["", m.NOTE.read_text()]
        for arm in ("active", "daily"):
            for path in sorted((root / arm).glob("visit-*/note.md")):
                notes.append(path.read_text())
        for note in dict.fromkeys(notes):
            for seed in plan["heldout_seeds"]:
                probe(m, root, seed, note)
        return
    if args.operation == "summary":
        print(json.dumps(summarize(root, plan), indent=2))
        return
    sim = m.opening()
    try:
        restore(sim, m.TRACK)
        note = m.NOTE.read_text()
        if args.operation == "mechanical":
            folder = root / "mechanical" / str(args.arg or 6101)
            start(sim, folder)
            layout = m.layout(sim, int(args.arg or 6101))
            m.stage(sim, layout, folder)
            save(folder / "check.json", m.measure_setup(sim, layout))
            print(load(folder / "check.json"))
            return
        for visit_number in (2, 3):
            previous = root / args.arg / f"visit-{visit_number}"
            if (previous / "note.md").is_file():
                resume_world(sim, previous)
                note = (previous / "note.md").read_text()
                continue
            sim, note = visit(m, root, sim, args.arg, visit_number, note, plan)
            # The file is ready for a separate fresh process to probe.
    finally:
        stop(sim)


def summarize(root, plan):
    def checkpoint(note):
        h = hashlib.sha256(note.encode()).hexdigest()[:18]
        rows = []
        for seed in plan["heldout_seeds"]:
            path = root / "probes" / h / str(seed) / "score.json"
            if path.exists():
                s = load(path)
                rows.append(dict(seed=seed, completed=s["completed"], match=s["preference_match"]))
        return rows

    arms = {}
    for arm in ("active", "daily"):
        visits = []
        for v in (2, 3):
            f = root / arm / f"visit-{v}"
            if not (f / "note.md").exists():
                continue
            s = load(f / "attempt/score.json")
            visits.append(
                dict(
                    visit=v,
                    completed=s["completed"],
                    match=s["preference_match"],
                    corrected=(f / "audit/reply.json").exists(),
                    selected=load(f / "layout.json")["chosen"],
                    heldout=checkpoint((f / "note.md").read_text()),
                )
            )
        arms[arm] = visits
    result = {
        "opening": str(root / "opening-note.md"),
        "empty_heldout": checkpoint(""),
        "opening_heldout": checkpoint((root / "opening-note.md").read_text()),
        "arms": arms,
    }
    save(root / "summary.json", result)
    return result


if __name__ == "__main__":
    main()
