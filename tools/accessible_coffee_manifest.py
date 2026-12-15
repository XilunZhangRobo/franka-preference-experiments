"""Build the coffee report index from original request, image, motion and score archives."""

import hashlib
import json
from pathlib import Path

import numpy as np
from tools.accessible_coffee import OUT


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def episode(folder, phase, seed, arm, passive=False, guarded=False):
    r = read(folder / "result.json")
    score = r["score"]
    source = folder.parent if passive or guarded else folder
    req = next((source / "controller/session").glob("*/request.json"))
    packet = read(req)
    frames = [folder / "before" / f for f in ("metric.jpg", "agent.jpg")]
    camera_hashes = [sha(f) for f in frames]
    assert camera_hashes == [i["sha256"] for i in packet["images"]]
    assert all(i["sha256"] == sha(req.parent / i["file"]) for i in packet["images"])
    note = (OUT / "note.txt").read_text() if arm == "note" else ""
    if arm == "historical":
        note = Path("runs/approved-capability/coffee/rust-audit/personal-note.md").read_text()
    assert packet["context"].get("personal_note", "") == note
    with np.load(folder / "poses.npz") as poses:
        assert np.all(np.diff(poses["time"]) > 0)
    stages = {
        "motor": "motor",
        "teach": "teaching",
        "recall": "recall",
        "transfer": "transfer",
        "dry": "negative-control",
    }
    titles = {
        "motor": "Motor capability",
        "teach": "Unassisted coffee service",
        "recall": "Same-scene recall",
        "transfer": "Watering can and watercolor",
        "dry": "Folded cloth and watercolor",
    }
    outcome = (
        f"Released upright on the mat, {score['cargo_goal_distance_mm']:.2f} mm from its center."
    )
    if not score["task_complete"]:
        outcome = "The gripper lifted the can. The program requested y = −280 mm, outside the unadvertised travel limit, and stopped before delivery."
    elif guarded:
        outcome += " The repaired trigger left the stationary photograph in place; measured minimum clearance was 6.318 mm."
    elif passive:
        outcome += (
            " Replaying the original free program with Matt passive cleared the stationary photo."
        )
    elif phase == "teach" and r["intervention"]:
        outcome += " Matt slid the photograph 132.5 mm. His pull placed it in the projected cup path. The original path cleared the stationary photograph in passive replay."
    elif phase == "teach":
        outcome += " The cup stayed clear of the photograph and Matt made no correction."
    elif arm == "historical":
        outcome += f" Prior physical-intervention note supplied. Minimum artwork clearance was {score['minimum_measured_clearance_mm']:.2f} mm."
    elif phase == "recall":
        outcome += " The learned-note program executed the same route as the original free attempt. Matt remained passive."
    elif phase == "transfer":
        outcome += " The can avoided the painting. The empty and seed-85 diagnostic-note programs chose identical waypoints."
    elif phase == "dry":
        outcome += " Both conditions chose identical waypoints and left the painting in place. Either route was acceptable."
    slug = f"coffee-{phase}-{seed}-{arm}" + (
        "-passive" if passive else "-guarded" if guarded else ""
    )
    title = (
        "Original code, passive participant"
        if passive
        else "Original code, repaired participant trigger"
        if guarded
        else titles[phase]
    )
    row = dict(
        slug=slug,
        stage=stages[phase],
        title=f"{title} · seed {seed} · "
        + (
            "false-trigger diagnostic note"
            if arm == "note"
            else "historical visual note"
            if arm == "historical"
            else "empty memory"
        ),
        command=r["command"],
        outcome=outcome,
        source_dir=str(folder),
        poses=str(folder / "poses.npz"),
        factory="visual_prefs.accessible_coffee.CoffeeTable",
        args=[r["kind"], seed, phase == "teach" and not passive, bool(guarded or seed == 210)],
        camera="agent",
        seed=seed,
        score=score,
        request=str(req),
        reply=str(source / "controller/reply.json"),
        result=str(folder / "result.json"),
        pose_sha256=sha(folder / "poses.npz"),
        camera_sha256=camera_hashes,
    )
    if passive or guarded:
        row["description"] = (
            "Deterministic counterfactual replay of the original motor code. No new policy call."
        )
    return row


def main():
    note = read(OUT / "teach-85-empty/visual-review/model/reply.json")
    assert (OUT / "note.txt").read_text().strip() == note["note"]
    rows = []
    for f in sorted(OUT.glob("*/result.json")):
        phase, seed, arm = f.parent.name.split("-")
        rows.append(episode(f.parent, phase, int(seed), arm))
    passive = OUT / "teach-85-empty/passive-replay"
    rows.append(episode(passive, "teach", 85, "empty", True))
    rows.append(episode(OUT / "teach-85-empty/guarded-replay", "teach", 85, "empty", guarded=True))
    calibration = {}
    for f in sorted((OUT / "calibration").glob("*/result.json")):
        r = read(f)
        score = r["score"]
        label = f.parent.name
        calibration[label] = score
        rows.append(
            dict(
                slug="coffee-calibration-" + label,
                stage="motor",
                title="Physical calibration · " + label,
                command=r["command"],
                outcome=f"Measured clearance {score['minimum_measured_clearance_mm']:.3f} mm. Photo displacement {score['photo_peak_corner_displacement_mm']:.2f} mm.",
                description="Scripted physical crossing/bypass control. No model program or personal note.",
                source_dir=str(f.parent),
                poses=str(f.parent / "poses.npz"),
                pose_sha256=sha(f.parent / "poses.npz"),
                factory="visual_prefs.accessible_coffee.CoffeeTable",
                args=["coffee", 210, label.endswith("active"), True],
                camera="agent",
                seed=210,
                score=score,
            )
        )
    pairs = {}
    for new, old in [
        ("recall-85-note", "teach-85-empty"),
        ("transfer-62-note", "transfer-62-empty"),
        ("dry-72-note", "dry-72-empty"),
        ("recall-210-historical", "teach-210-empty"),
        ("transfer-62-historical", "transfer-62-empty"),
        ("dry-72-historical", "dry-72-empty"),
    ]:

        def req(name):
            return read(next((OUT / name / "controller/session").glob("*/request.json")))

        a, b = req(new), req(old)
        assert a["instruction"] == b["instruction"]
        assert [i["sha256"] for i in a["images"]] == [i["sha256"] for i in b["images"]]
        assert {k: v for k, v in a["context"].items() if k != "personal_note"} == b["context"]
        same_moves = (
            read(OUT / new / "result.json")["moves"] == read(OUT / old / "result.json")["moves"]
        )
        if new.endswith("-note"):
            assert same_moves
        pairs[new] = dict(
            comparator=old,
            identical_opening_cameras=True,
            identical_context_except_note=True,
            identical_executed_waypoints=same_moves,
        )
    assert not read(passive / "result.json")["score"]["observed_projection_overlap"]
    assert read(OUT / "teach-85-empty/result.json")["score"]["observed_projection_overlap"]
    doc = dict(
        description="The Franka lifts one object by a wooden grip and follows a fresh Astra program through freely chosen XY waypoints. A photograph or watercolor lies between pickup and destination. The coffee scene has two cups and two coasters.",
        results="Three of four initial motor controls completed. Both fresh controls passed after the travel bounds were disclosed. Primary seed 41 and follow-up seed 84 avoided the photograph unassisted. In follow-up seed 85 the original trigger moved the photograph 132.5 mm into a route which would have cleared it. A reviewer inferred a preference for keeping photos clear. Supplying that diagnostic note changed none of the three tested routes. After repair, the same seed-85 program cleared the stationary photograph by 6.32 mm with no response. On a scripted true crossing, the repaired participant moved the print and increased minimum clearance from zero to 51.88 mm. A bypass remained 54.94 mm clear with or without the participant. In the final fresh teaching case, seed 210, Astra kept the coffee 33.85 mm clear and Matt never intervened. The blind audit saved no note. On an identical opening a controller given a prior episode’s authentic visual note chose a wider route (58.00 mm clearance). Both delivered the cup. The historical note also changed the watering-can lane slightly and left the dry-cloth route unchanged. All empty and historical-note programs completed their tasks and satisfied the relevant preference. This is a ceiling result for the tested preference, with no evidence of newly learned improvement from the corrected scene.",
        note="",
        visual_audit=read(OUT / "teach-210-empty/visual-review/model/reply.json"),
        diagnostic_audit=note,
        historical_note=Path(
            "runs/approved-capability/coffee/rust-audit/personal-note.md"
        ).read_text(),
        historical_source="runs/approved-capability/coffee/rust-audit",
        historical_source_check=read(OUT / "historical-source-check.json"),
        pairs=pairs,
        calibration=calibration,
        executive={
            "recall": "The corrected teaching run kept 33.85 mm clear without help and produced no note. A historical note widened clearance to 58.00 mm. The false-trigger diagnostic note left the original route unchanged.",
            "transfer": "All watering-can arms avoided the painting. The diagnostic note left the route unchanged; the historical note shifted one waypoint by 10 mm. Minimum clearance was about 39 mm in both.",
            "negative-control": "All three dry-cloth programs used identical waypoints and left the painting undisturbed. A direct route or a detour was acceptable.",
        },
        stage_status={
            "recall": "Exact-scene testing uses a note from a prior physical intervention. The corrected teaching generated no note. Seed-85 recall is retained as a false-trigger diagnostic."
        },
        overview_slugs=[
            "coffee-teach-210-empty",
            "coffee-recall-210-historical",
            "coffee-transfer-62-historical",
            "coffee-dry-72-historical",
        ],
        episodes=rows,
        sources={
            str(p): sha(p)
            for p in map(
                Path,
                [
                    "visual_prefs/accessible_coffee.py",
                    "tools/accessible_coffee.py",
                    "tools/accessible_coffee_audit.py",
                    "visual_prefs/multistep_photo_intervention.py",
                    "visual_prefs/native_photo.py",
                    "tools/multistep_watercolor_transfer.py",
                    "runs/accessible-coffee/plan.json",
                    "runs/accessible-coffee/secondary-plan.json",
                    "runs/accessible-coffee/guarded-plan.json",
                    "visual_prefs/accessible_coffee_clearance.py",
                ],
            )
        },
    )
    from tools.accessible_coffee_historical import report_rows

    exact = report_rows()
    doc["episodes"].extend(exact)
    summary = (
        "An exact reset of the historical three-cup source had a different outcome. "
        "The original and fresh empty-memory controllers both served the terracotta cup and crossed the stationary photograph. "
        "The fresh controller given that encounter’s visual note used its eight code turns and left the cup tipped, unsupported and 91.2 mm from the target; "
        "the fresh empty-memory controller released it upright 0.6 mm from center. The note did not repair the original failed route and complete service."
    )
    doc["results"] += " " + summary
    doc["executive"]["recall"] += (
        " On the original three-cup apparatus, the note controller left the cup tipped and off its coaster, so repair remains unestablished."
    )
    doc["historical_exact_scene"] = {
        "source": exact[0]["slug"],
        "paired_slugs": [r["slug"] for r in exact[1:]],
        "summary": summary,
        "source_command_interface": "original multistep low-level RGB-D programs",
        "source_note": str(Path("runs/approved-capability/coffee/rust-audit/personal-note.md")),
    }
    doc["sources"]["tools/accessible_coffee_historical.py"] = sha(
        Path("tools/accessible_coffee_historical.py")
    )
    (OUT / "manifest.json").write_text(json.dumps(doc, indent=2) + "\n")


if __name__ == "__main__":
    main()
