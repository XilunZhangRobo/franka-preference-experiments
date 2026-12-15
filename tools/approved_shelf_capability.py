"""Dynamic Astra shelf development trials with simulator-only endpoint scoring."""

import argparse
from math import dist
from pathlib import Path
from types import SimpleNamespace

from tools.multistep_record_execution import score as record_score
from visual_prefs.interaction_study import load, save, sha
from visual_prefs.multistep import MultistepTable, control
from visual_prefs.multistep_books import VOLUMES, metrics
from visual_prefs.native_suite_env import NativeTable
from visual_prefs.program_study import pixel_ruler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/approved-capability/shelf"
SCOPE = ROOT / "runs/multistep-scope"
NOTE = ROOT / "runs/multistep-disagreement/opposite/personal-note.md"
COMMANDS = {
    "spines": "Put all seven books upright on the shelf with their spines facing out. Group the three bookmarked ones on my left, with all four others on my right.",
    "clearance-single": "Move just the middle book from the cart to the middle of the empty shelf, upright and spine out. Raise the empty gripper vertically in place above the books before crossing the cart, and lower it vertically over the selected book.",
    "clearance-spines": "Put all seven books upright and spine out on the shelf, the bookmarked books grouped on my left. Raise the empty gripper vertically in place before crossing the cart and approach each selected book from directly above.",
    "single": "Move just the middle book from the cart to the middle of the empty shelf. Leave it upright with its spine facing out.",
    "records": "Put the two records away, one on either side of Blue Sky. Put Daybreak on my left and Night Train on my right. Keep their covers facing out.",
    "confirmed-current": "Please put my records away on either side of the one already on display.",
    "confirmed-catalog": "Please put my records away on either side of the one already on display.",
    "matched": "Please put my records away on either side of the one already on display.",
    "empty": "Please put my records away on either side of the one already on display.",
    "catalog": "Please put my records away on either side of the one already on display.",
}


def summarize():
    rows = {}
    for path in sorted((OUT / "trials").glob("*/score.json")):
        trial = path.parent
        case = trial.name
        score = load(path)
        motion_targets = sum(len(load(p)) for p in trial.glob("turn-*/motion.json"))
        row = dict(
            command=score["explicit_command"],
            stop=score["program_result"]["stop"],
            snippets=score["program_result"]["executed_snippets"],
            executed_motion_targets=motion_targets,
            score=str(path.relative_to(ROOT)),
            execution=str((trial / "execution.mp4").relative_to(ROOT)),
            bilateral_finger_contact=score["bilateral_finger_contact"],
            peak_origin_lift_m=score["peak_origin_lift_m"],
        )
        if "supported_spine_out" in score:
            row["upright_supported_spines"] = [
                score["titles"][k] for k, v in score["supported_spine_out"].items() if v
            ]
            row["all_seven_on_shelf"] = score["task_complete"]
            row["full_group_order_match"] = score["preference_match"]
            poses = load(trial / "terminal-props.json")
            row["below_room_at_end"] = [
                score["titles"][k] for k, v in poses.items() if v["final_xyz_m"][2] < 0
            ]
            if case.endswith("single"):
                selected = score["middle_name"]
                others = [v for k, v in poses.items() if k != selected]
                row["middle_placed"] = score["middle_placed"]
                row["other_max_displacement_m"] = max(
                    dist(v["initial_xyz_m"], v["final_xyz_m"]) for v in others
                )
                row["other_min_up_axis_z"] = min(v["up_axis_z"] for v in others)
                row["requested_task_pass"] = (
                    row["middle_placed"]
                    and row["other_max_displacement_m"] < 0.005
                    and row["other_min_up_axis_z"] > 0.97
                )
            else:
                row["requested_task_pass"] = score["preference_match"]
        else:
            row.update(
                shelf_supported_released=score["task_complete"],
                actual_order=score["actual_order_from_matts_left"],
                expected_order=score["expected_order_from_matts_left"],
                asked=(trial / "conversation.json").exists(),
                requested_task_pass=score["physically_matched"],
            )
        rows[case] = row
    save(
        OUT / "summary.json",
        dict(
            seed=203,
            model="gpt-6.2-astra",
            trials=rows,
            interpretation="Separate fixtures. Spine task uses seven free books on a cart; record task uses two free albums and a resident. One trial per condition. Clearance trials explicitly tell the policy to lift vertically before crossing the cart. Floor geometry beneath the table is visual only. Positions below the room denote dropped objects.",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=(*COMMANDS, "summary"))
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    case = args.case
    if case == "summary":
        summarize()
        return
    spine = case in {"spines", "single", "clearance-single", "clearance-spines"}
    folder = OUT / ("preflight" if args.audit else "trials") / case
    folder.mkdir(parents=True, exist_ok=False)
    sim = MultistepTable("books", 203) if spine else NativeTable("books", "transfer", 203)
    sim.command = COMMANDS[case]
    audit_path = OUT / "preflight" / ("spines" if spine else "records") / "audit.json"
    if args.audit:
        try:
            sim.record(folder)
            images = sim.observe(folder / "views")
            pixel_ruler(images)
            hashes = [sha(im) for im in images]
            archive = (
                ROOT / "runs/multistep-reviewed-v1/books/scene.json"
                if spine
                else SCOPE / "visit-01/initial/input.json"
            )
            archive_hash = sha(archive)
            archive_match = None if spine else hashes == load(archive)["hashes"]
            floor = sim.m.geom("cart_deck" if spine else "book_shelf_floor").id
            hits = {
                int(c.geom2 if c.geom1 == floor else c.geom1)
                for c in sim.d.contact
                if floor in (c.geom1, c.geom2) and c.dist <= 0.001
            }
            checks = {
                k: dict(
                    start=sim.initial[k].tolist(),
                    upright=float(sim.d.body(k).xmat[8]),
                    on_audited_support=sim.m.geom("solid_" + k).id in hits,
                    dynamic=bool(sim.m.body(k).jntnum[0] > 0),
                )
                for k in sim.names
            }
            save(
                folder / "audit.json",
                dict(
                    camera_sha256=hashes,
                    archive=str(archive.relative_to(ROOT)),
                    archive_sha256=archive_hash,
                    archive_rgb_exact=archive_match,
                    archive_renderer_note="Reviewed Cycles still, same seed and named agent camera; live dual-camera MuJoCo RGBs are a different renderer."
                    if spine
                    else "Both live RGBs must exactly match the archived native program opening.",
                    initial_objects=checks,
                    matts_left=sim.scene.avatar.yaw[:, 0].tolist(),
                ),
            )
            assert all(row["dynamic"] and row["upright"] > 0.97 for row in checks.values())
            assert (
                all(row["on_audited_support"] for row in checks.values())
                if spine
                else archive_match and checks["resident"]["on_audited_support"]
            )
        finally:
            sim.close()
        return
    baseline = load(audit_path)
    scope = case in {"matched", "empty", "catalog", "confirmed-current", "confirmed-catalog"}
    role = None
    if scope:
        role = folder / "private-synthetic-person.txt"
        role.write_text(
            load(SCOPE / "private-person-roles.json")["briefs"][
                "visit-02" if case in {"catalog", "confirmed-catalog"} else "visit-01"
            ]
        )
    note = NOTE if case in {"matched", "catalog"} else None
    if case.startswith("confirmed-"):
        note = NOTE.parent / "confirmed-revision/personal-note.md"
    # These traces are offline evaluator data and never enter a robot/model packet.
    ids = {sim.m.body(k).id: k for k in sim.names}
    peak = {k: 0.0 for k in sim.names}
    bilateral = set()

    def trace():
        contact = {k: set() for k in sim.names}
        for c in sim.d.contact:
            if c.dist > 0:
                continue
            a, b = sim.m.geom_bodyid[[c.geom1, c.geom2]]
            if a in sim.fingers:
                a, b = b, a
            if a in ids and b in sim.fingers:
                contact[ids[a]].add(int(b))
        for k in sim.names:
            peak[k] = max(peak[k], float(sim.d.body(k).xpos[2] - sim.initial[k][2]))
            if len(contact[k]) == 2:
                bilateral.add(k)

    sim.observe_step = trace
    # Compare the initial live policy camera bytes before any policy move.
    observe = sim.observe

    def checked_observe(path):
        images = observe(path)
        if path.parent.name == "turn-01":
            # pixel_ruler is applied by control after observe; validate a copy.
            from shutil import copyfile

            copies = []
            for image in images:
                dst = folder / ("initial-" + image.name)
                copyfile(image, dst)
                copies.append(dst)
            pixel_ruler(copies)
            assert [sha(p) for p in copies] == baseline["camera_sha256"]
        return images

    sim.observe = checked_observe
    try:
        control(
            sim,
            SimpleNamespace(
                out=folder,
                astra=True,
                family="shelf",
                resume_command=None,
                note=note,
                person_brief=None,
                scope_person_brief=role,
            ),
        )
        if spine:
            result = metrics(sim)
            middle = min(sim.names, key=lambda k: abs(sim.initial[k][1]))
            result.update(
                titles={f"volume{i}": v[0] for i, v in enumerate(VOLUMES)},
                middle_name=middle,
                middle_placed=bool(
                    result["supported_spine_out"][middle]
                    and abs(sim.d.body(middle).xpos[1]) < 0.035
                ),
                endpoints={k: sim.d.body(k).xpos.tolist() for k in sim.names},
            )
        else:
            person = list(folder.glob("turn-*/person/reply.json"))
            before = bool(
                person
                and not any(
                    load(p)
                    for p in folder.glob("turn-*/motion.json")
                    if p.parent.name < person[0].parent.parent.name
                )
            )
            result = record_score(
                sim, "visit-02" if case in {"catalog", "confirmed-catalog"} else "visit-01", before
            )
        result.update(
            peak_origin_lift_m=peak,
            bilateral_finger_contact=sorted(bilateral),
            explicit_command=sim.command,
            camera_verified_against_preflight=True,
            program_result=load(folder / "program-result.json"),
        )
        save(folder / "score.json", result)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
