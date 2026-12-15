"""Reconstruct packing and desk choices directly from the archived MuJoCo joint tracks."""

import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from tools.check_repeated_evidence import verify_turn
from tools.keepsake_report import page
from tools.replay_load import ROOT, trial
from visual_prefs.interaction_study import load, save

CHECK = ROOT / "packing-desk-check-v1"
OUTPUT = Path("reports/replay-load-diagnostic")
TARGETS = {"packing": {"a": "item0", "b": "item1"}, "workspace": {"a": "pottery", "b": "garden"}}


def repeat_cell(cell):
    task, p, b, d = (cell[k] for k in ("task", "person", "block", "extra"))
    trial((task, p, b, d), CHECK / cell["method"], position=cell["slot"] - 1)


def observed_choice(folder, task):
    # The Panda and fingers occupy the first nine coordinates. Each free object's
    # seven coordinates start with its XYZ position. Identify objects by the
    # visible pickup position rather than the scorer's body-to-choice mapping.
    with np.load(folder / "poses.npz") as track:
        initial, final = track["qpos"][[0, -1], 9:].reshape(2, -1, 7)[:, :, :3]
    order = np.argsort(initial[:, 0])
    if task == "packing":
        identities, source_x = ("item1", "item0", "item2"), (-0.255, 0, 0.255)
        destination, height = (-0.255, 0.050), 0.767
    else:
        identities, source_x = ("pottery", "garden"), (-0.130, 0.130)
        destination, height = (0.070, 0.060), 0.750
    assert np.allclose(initial[order, 0], source_x, atol=0.002)
    assert np.allclose(initial[:, 1], -0.174, atol=0.002)
    positions = final[order]
    distances = np.linalg.norm(positions[:, :2] - destination, axis=1)
    occupied = (distances < 0.034) & (np.abs(positions[:, 2] - height) < 0.005)
    assert occupied.sum() == 1, (folder, positions)
    number = np.flatnonzero(occupied)[0]
    return identities[number], float(distances[number])


def write_report(curves, rows, summary):
    body = f"""<p>We identified the object that reached the destination directly from its initial and final MuJoCo joint coordinates. All {summary["fixed_and_randomized_exported_rows_verified"]} profile scores in the original fixed and randomized packing and desk tables agree with that reconstruction. We then asked fresh controllers to execute 36 of the original input packets again. The repeat keeps the original instruction, ordered image bytes, visit position and layout.</p>
<h2>How often each person received the desired object</h2>
<p>Each cell counts matches out of three. The three cases use the original background orders. Each repeat is one additional model draw for each case.</p>
<table><tr><th>Task and person's preference</th><th>Added visits</th><th>Fixed, original</th><th>Fixed, repeat</th><th>Random slot, original</th><th>Random slot, repeat</th></tr>"""
    for t, p, who, doses in (
        ("packing", "b", "Packing · work proof", ("8", "100")),
        ("workspace", "a", "Desk · pottery", ("8", "420")),
        ("workspace", "b", "Desk · gardening", ("8", "420")),
    ):
        for d in doses:
            body += f"<tr><td>{who}</td><td>+{d}</td>"
            for study in ("fixed", "repeat-fixed", "randomized", "repeat-randomized"):
                body += f"<td>{curves[study, t, d, p]}/3</td>"
            body += "</tr>"
    body += f"</table><p>{summary['same_packet_changed_choice']} of the 36 fresh controllers chose a different object from the original controller on identical input. The family-first person received the birthday card in all six original fixed-slot packing runs across +8 and +100. The repeat targeted the work-first person whose outcome changed.</p>"
    body += """
<h2>What Astra did</h2>
<p>On the original +8 work-first trials, the first and middle controllers justified protecting the family card. The last controller described the proof as the right item and then sent the center pickup, the birthday card, to the sleeve. At +100, all three accounts identified the work proof and all three programs moved the left pickup, the proof, into the sleeve. Each history contained the same single coffee correction for this person.</p>
<p>The desk control provides another explanation for rising scores. All three cold controllers chose pottery. All three controllers seeing 100 background visits with the shelving demonstration removed chose gardening. A general shift in item choice can help one person and hurt the other. The model's written account is evidence about its reported interpretation; the physical score comes from the joint track.</p>
<p>The original loading schedule placed all four other benchmark-task visits among the first eight distractors. The next 92 came from the seven recurring household tasks. Increasing length changes the mix, and the randomized design also draws new slots at each length. These observations do not identify an independent benefit from adding more visits.</p>
<p><a href="../replay-load/packing-8-late-b.html">+8 account and program</a> · <a href="../replay-load/packing-100-late-b.html">+100 account and program</a> · <a href="physical-choices.csv">Physical measurements for every audited trial</a> · <a href="verification.json">Verification counts</a></p>
<h2>Fresh repeat rollouts</h2><ul>"""
    for study, task, d, b, p, wanted, actual, ok, _, _, source in rows:
        if study.startswith("repeat-"):
            body += f'<li>{task} · {study} · +{d} · {b} · target {wanted} · observed {actual} · {"match" if ok else "miss"} · <a href="../../{source}/execution.mp4">Video</a> · <a href="../../{source}/controller/reply.json">Astra’s program and account</a></li>'
    (OUTPUT / "index.html").write_text(page("Why the packing and desk curves rose", body + "</ul>"))


def audit():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result_rows, fresh_ids = [], set()
    changed = 0
    curves = Counter()
    original = Path("reports/replay-load")
    exported = {}
    for study, filename, dose_col in (
        ("fixed", "observations.csv", "dose"),
        ("randomized", "randomized.csv", "additional_visits"),
    ):
        with (original / filename).open() as f:
            for r in csv.DictReader(f):
                if r["task"] in TARGETS:
                    exported[
                        study,
                        r["task"],
                        r[dose_col],
                        r.get("block") or r["background_order"],
                        r["profile"],
                    ] = r
    exported_count = len(exported)
    for study, root in (
        ("fixed", ROOT / "trials"),
        ("randomized", ROOT / "random-position/trials"),
        ("refinement", ROOT / "packing-refinement/trials"),
        ("camera-only", ROOT / "camera-only/trials"),
        ("repeat-fixed", CHECK / "fixed"),
        ("repeat-randomized", CHECK / "randomized"),
    ):
        for task in TARGETS:
            for file in sorted((root / task).glob("*/*/*/score.json")):
                f = file.parent
                d, b, p = f.parts[-3:]
                stored = load(file)
                actual, distance = observed_choice(f, task)
                assert (
                    stored["physical"]["task_complete"] and actual == stored["physical"]["choice"]
                )
                th, cnt = verify_turn(f / "controller")
                assert th == stored["thread"] and th not in fresh_ids and cnt == stored["images"]
                fresh_ids.add(th)
                attempts = [
                    reply.parent
                    for reply in (f / "controller/session").glob("*/attempt-*/result.json")
                    if load(reply)["thread_id"] == th
                ]
                assert len(attempts) == 1
                argv = load(attempts[0] / "argv.json")
                image_args = [argv[i + 1] for i, v in enumerate(argv) if v == "-i"]
                assert image_args == [
                    im["file"] for im in load(attempts[0].parent / "request.json")["images"]
                ]
                if study.startswith("repeat-"):
                    where = (
                        ROOT
                        / ("trials" if study == "repeat-fixed" else "random-position/trials")
                        / task
                        / d
                        / b
                        / p
                    )
                    assert load(f / "controller/input.json") == load(
                        where / "controller/input.json"
                    )
                    assert load(f / "manifest.json") == load(where / "manifest.json")
                    original_choice, _ = observed_choice(where, task)
                    changed += int(actual != original_choice)
                for profile in ("a", "b") if p == "shared" else (p,):
                    wanted = TARGETS[task][profile]
                    key = study, task, d, b, profile
                    if key in exported:
                        r = exported.pop(key)
                        assert r["target"] == wanted and (r["match"] == "True") == (
                            actual == wanted
                        )
                        assert (r.get("choice") or r["physical_choice"]) == actual
                    result_rows.append(
                        (
                            *key,
                            wanted,
                            actual,
                            actual == wanted,
                            round(distance * 1000, 2),
                            th,
                            str(f),
                        )
                    )
                    if actual == wanted:
                        curves[study, task, d, profile] += 1
    assert not exported
    assert len(fresh_ids) == 218, len(fresh_ids)
    with (OUTPUT / "physical-choices.csv").open("w") as out:
        w = csv.writer(out)
        w.writerow(
            (
                "comparison",
                "task",
                "extra_visits",
                "order",
                "profile",
                "target",
                "observed_from_joint_track",
                "match",
                "center_error_mm",
                "thread",
                "source",
            )
        )
        w.writerows(result_rows)
    summary = {
        "unique_programs_checked": len(fresh_ids),
        "exact_input_reruns": len(load(CHECK / "design.json")["cells"]),
        "same_packet_changed_choice": changed,
        "fixed_and_randomized_exported_rows_verified": exported_count,
        "matches": {"|".join(k): v for k, v in sorted(curves.items())},
    }
    save(OUTPUT / "verification.json", summary)
    write_report(curves, result_rows, summary)
    print(len(fresh_ids), "unique executed programs verified from joint coordinates.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", action="store_true")
    if parser.parse_args().repeat:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(repeat_cell, load(CHECK / "design.json")["cells"]))
    audit()
