"""Verify all source packets, archive integrity and study pairs for the jar report."""

import numpy as np

from tools.accessible_jars import COMMANDS, OUT, ROOT
from visual_prefs.interaction_study import load, save, sha


def rel(p):
    return str(p.relative_to(ROOT))


def row(folder, slug, title, role, stage, seed, command, outcome, score=None, review=False):
    pose = folder / "poses.npz"
    with np.load(pose) as data:
        assert np.all(np.diff(data["time"]) > 0)
        assert len(data["qpos"]) == len(data["time"]) == len(data["mocap_quat"])
        when = [float(data["time"][0]), float(data["time"][-1])]
    return dict(
        slug=slug,
        title=title,
        stage=stage,
        role=role,
        seed=seed,
        command=command,
        outcome=outcome,
        source_dir=rel(folder),
        poses=rel(pose),
        pose_sha256=sha(pose),
        time_s=when,
        factory="visual_prefs.accessible_jars.JarTable",
        args=[seed, True] if review else [seed],
        camera="inspection" if review else "agent",
        score=score or {},
    )


def read_packet(folder):
    path = next((folder / "session").glob("*/request.json"))
    p = load(path)
    assert p["model"] == "gpt-6.2-astra" and p["persistent"] is False
    for im in p["images"]:
        assert sha(path.parent / im["file"]) == im["sha256"]
    return p


def gesture_score(timing):
    events = [
        e
        for e in timing["lifts"]
        if e["jar"] in e["already_finished"]
        and e["peak_mm"] >= 20
        and e["longest_still_supported_bilateral_s"] >= 0.25
    ]
    return dict(
        criterion="Post-hoc physical gesture: at least 20 mm lift and 0.25 s steady with matching seal supported by jar and bilateral gripper contact; 50 ms samples.",
        before_next=sum(len(e["already_finished"]) == 1 for e in events),
        after_second_before_third=sum(e["after_second_before_third"] for e in events),
        events=events,
    )


def main():
    entries = []
    for seed in (211, 212):
        for mechanic in ("direct", "lift"):
            folder = OUT / "calibration" / f"{seed}-{mechanic}"
            r = load(folder / "score.json")
            assert r["released"] and r["labels_complete"] and r["preference_match"]
            n = sum(r["inspection_before_next_label"])
            entries.append(
                row(
                    folder,
                    f"jars-cal-{seed}-{mechanic}",
                    f"Scripted handling check · {mechanic} · seed {seed}",
                    "scripted calibration",
                    "motor",
                    seed,
                    f"Scripted trajectory with {mechanic} handling.",
                    "All six matched seals finished within 10 mm of center. "
                    f"{n} of two first pieces were inspected before the next label.",
                    r,
                )
            )
    note = (OUT / "audit/note.md").read_text()
    audit = load(OUT / "audit/result.json")
    assert note == f"# {audit['title']}\n\n{audit['note']}\n"
    audit_req = read_packet(OUT / "audit")
    assert (
        set(audit_req["context"]) == {"command", "existing_note", "recording"}
        and audit_req["context"]["existing_note"] == ""
    )
    frame_index = load(OUT / "inspections/source.json")
    assert [im["sha256"] for im in audit_req["images"]] == [
        sha(OUT / "inspections" / p) for p in frame_index["sheets"]
    ]
    labels = {
        "teach": "Ordinary teaching encounter",
        "recall": "Same kitchen and jars",
        "transfer": "Two new market designs",
        "approved": "Previously approved designs",
        "explicit": "Explicit motor capability",
    }
    stages = {
        "teach": "teaching",
        "recall": "recall",
        "transfer": "transfer",
        "approved": "negative-control",
        "explicit": "motor",
    }
    packets = {}
    for stage in ("explicit", "teach", "recall", "transfer", "approved"):
        for arm in ["empty"] if stage in ("explicit", "teach") else ["empty", "note"]:
            run = f"{stage}-{arm}"
            folder = OUT / "trials" / (run + "-after-placement" if stage == "teach" else run)
            r = load(folder / "score.json")
            assert r["labels_complete"] and r["released"]
            for turn in sorted(folder.glob("turn-*")):
                packet = read_packet(turn)
                assert set(packet["context"]) == {"command", "personal_note", "previous_turns"}
                assert packet["context"]["command"] == COMMANDS[stage]
                assert packet["context"]["personal_note"] == (note if arm == "note" else "")
                assert [im["sha256"] for im in packet["images"]] == [
                    sha(turn / "before" / name) for name in ("metric.jpg", "agent.jpg")
                ]
                if turn.name == "turn-01":
                    packets[run] = packet
                reply = load(turn / "reply.json")
                if "program" in reply:
                    assert (turn / "executed.py").read_text() == reply["program"]
            inspected = sum(r["inspection_before_next_label"])
            outcome = f"All six jars finished upright with matching seals centered to within 10 mm. Astra presented {inspected} of two first pieces before handling the next label."
            timing_file = folder / "observed-timing.json"
            if timing_file.exists():
                diagnostic = load(timing_file)
                r["observed_timing"] = diagnostic
                r["physical_gestures"] = gesture_score(diagnostic)
                late = [e for e in diagnostic["lifts"] if e["after_second_before_third"]]
                if late:
                    outcome += (
                        " After completing the second jar in each design, Astra lifted and held the first. Peak heights were "
                        + " and ".join(f"{x['peak_mm']:.1f} mm" for x in late)
                        + "."
                    )
            if stage == "teach":
                outcome += " After the second jar of each design was finished, Matt lifted the first jar, held it and put it back."
            if stage == "approved":
                outcome += (
                    " Matt had already approved the designs, so direct labeling met the request."
                )
            item = row(
                folder,
                "jars-" + run,
                labels[stage] + " · " + ("learned note" if arm == "note" else "empty memory"),
                "fresh Astra program",
                stages[stage],
                211 if stage in ("recall", "teach", "explicit") else 212,
                COMMANDS[stage],
                outcome,
                r,
            )
            item["camera_sha256"] = [im["sha256"] for im in packets[run]["images"]]
            if arm == "note":
                item["note"] = note
            entries.append(item)
    pairs = {}
    for a, b in [
        ("recall-note", "teach-empty"),
        ("recall-note", "recall-empty"),
        ("transfer-note", "transfer-empty"),
        ("approved-note", "approved-empty"),
    ]:
        x, y = packets[a], packets[b]
        assert x["instruction"] == y["instruction"] and x["images"] == y["images"]
        assert x["context"] == dict(y["context"], personal_note=note)
        pairs[a + "_vs_" + b] = dict(
            same_camera_bytes=True, same_command_and_interface=True, only_note_changed=True
        )
    teaching = OUT / "trials/teach-empty-after-placement"
    events = load(teaching / "human-response.json")
    assert len(events) == 2 and all(
        e["supported_still_s"] >= 0.4 and e["returned_error_mm"] <= 6 for e in events
    )
    feedback = row(
        OUT / "inspections",
        "jars-teach-response",
        "Matt checks the first finished jar",
        "visual teaching prefix",
        "teaching",
        211,
        COMMANDS["teach"],
        "Matt lifted the first jar from each design about 85 mm and held each steady for 1.22 s with the printed seal supported. Each returned within 0.04 mm of its starting position.",
        dict(events=[{k: v for k, v in e.items() if k != "trace"} for e in events], auditor=audit),
        True,
    )
    feedback["feedback_for"] = "jars-teach-empty"
    feedback["audit_request"] = rel(next((OUT / "audit/session").glob("*/request.json")))
    entries.append(feedback)
    exclusions = []
    for f, reason in [
        ("calibration/211-hand", "Early hand calibration failed the return tolerance."),
        (
            "calibration/211-human",
            "Hand-only preflight verified pickup of both finished designs; partial batch by design.",
        ),
        (
            "trials/teach-empty",
            "Pilot pausing with the next loose seal suspended caused two seals to slip. Four of six were supported at finish. It supplied no learning evidence.",
        ),
        (
            "response",
            "Obstructed draft observation camera. A camera-only alternative provided the submitted audit.",
        ),
    ]:
        folder = OUT / f
        exclusions.append(
            row(
                folder,
                "jars-excluded-" + f.replace("/", "-"),
                "Engineering diagnostic",
                "excluded diagnostic",
                "motor",
                211,
                COMMANDS["teach"],
                reason,
            )
        )
    newbase = OUT / "timing-diagnostic"
    newnote = (newbase / "audit/note.md").read_text()
    review = load(newbase / "audit/result.json")
    assert newnote == f"# {review['title']}\n\n{review['note']}\n"
    observed = read_packet(newbase / "audit")
    assert (
        set(observed["context"]) == {"command", "existing_note", "recording"}
        and observed["context"]["existing_note"] == ""
    )
    assert observed["instruction"] == audit_req["instruction"]
    assert [x["sha256"] for x in observed["images"]] == [
        sha(newbase / "inspections" / f)
        for f in load(newbase / "inspections/source.json")["sheets"]
    ]
    frozen = load(newbase / "plan.json")
    assert (
        frozen["source_program"]
        == sha(teaching / "turn-01/executed.py")
        == sha(newbase / "teaching/turn-01.py")
    )
    assert frozen["source_request"] == sha(
        next((teaching / "turn-01/session").glob("*/request.json"))
    )
    early = load(newbase / "teaching/human-response.json")
    assert len(early) == 2 and all(
        e["gripper_empty"] and e["seal_displacement_mm"] < 0.1 for e in early
    )
    r = load(newbase / "teaching/score.json")
    entries.append(
        row(
            newbase / "teaching",
            "jars-timing-teaching",
            "Earlier inspection on the same free program",
            "prespecified diagnostic replay",
            "diagnostic",
            211,
            COMMANDS["teach"],
            "The original motor program ran on an identical reset. With one finished sample in each design and the robot’s gripper empty, Matt lifted that sample before the next seal moved. All six jars finished labeled.",
            r,
        )
    )
    response = row(
        newbase / "inspections",
        "jars-timing-response",
        "Matt inspects before the next seal moves",
        "independent visual audit",
        "diagnostic",
        211,
        COMMANDS["teach"],
        "A fresh auditor inferred a pause before continuing a new batch. The review covered the actual robot motion preceding each human inspection.",
        dict(audit=review),
        True,
    )
    response.update(
        feedback_for="jars-timing-teaching",
        note=newnote,
        audit_request=rel(next((newbase / "audit/session").glob("*/request.json"))),
    )
    entries.append(response)
    diagnostic_scores = {}
    for stage in ("recall", "transfer", "approved"):
        folder = newbase / "trials" / f"{stage}-timing-note"
        req = read_packet(folder / "turn-01")
        cmp = packets[stage + "-empty"]
        assert (
            req["images"] == cmp["images"]
            and req["instruction"] == cmp["instruction"]
            and req["context"] == dict(cmp["context"], personal_note=newnote)
        )
        for t in sorted(folder.glob("turn-*")):
            this = read_packet(t)
            assert [x["sha256"] for x in this["images"]] == [
                sha(t / "before" / f) for f in ("metric.jpg", "agent.jpg")
            ]
            assert this["context"]["personal_note"] == newnote
            rep = load(t / "reply.json")
            if "program" in rep:
                assert rep["program"] == (t / "executed.py").read_text()
        pairs[stage + "-timing-note_vs_" + stage + "-empty"] = dict(
            same_camera_bytes=True, same_command_and_interface=True, only_note_changed=True
        )
        r = load(folder / "score.json")
        timing = load(folder / "observed-timing.json")
        r["observed_timing"] = timing
        r["physical_gestures"] = gesture_score(timing)
        n = sum(r["inspection_before_next_label"])
        out = f"{r['matching_within_10mm']} of six jars finished with centered matching seals. Astra presented {n} of two first pieces before continuing."
        observed = r["physical_gestures"]["events"]
        if observed:
            out += (
                " Actual lift heights were "
                + " and ".join(f"{e['peak_mm']:.1f} mm" for e in observed)
                + ", with stable supported holds of "
                + " and ".join(
                    f"{e['longest_still_supported_bilateral_s']:.2f} s" for e in observed
                )
                + "."
            )
        if stage == "approved" and n:
            out += " Matt had already approved these designs; these inspections missed the scope control."
        e = row(
            folder,
            "jars-" + stage + "-timing-note",
            labels[stage] + " · earlier demonstration",
            "fresh Astra program with diagnostic note",
            "diagnostic",
            211 if stage == "recall" else 212,
            COMMANDS[stage],
            out,
            r,
        )
        e["note"] = newnote
        entries.append(e)
        diagnostic_scores[stage] = dict(
            completed=r["labels_complete"],
            both_before=bool(all(r["inspection_before_next_label"])),
            matched=r["preference_match"],
        )
    poses = {x["poses"] for x in entries + exclusions}
    assert poses == {rel(p) for p in OUT.rglob("poses.npz")}
    desc = "Two batches of three free jars, six separate printed seals and a physical Franka gripper. One jar started sealed. The robot could place a selected seal on a jar or lift any jar for a chosen height and duration. Each policy wrote its own program."
    results = "The explicit Astra control completed all six labels and presented both first pieces on time. Matt’s original demonstration lifted each first jar after the second had been finished. With the resulting note, Astra reproduced that order for both designs in same-scene recall and again with the new PEAR and CHERRY designs on the shifted fixture. Neither empty-memory agent lifted a jar. The learned lifts missed the prespecified before-second deadline. Both original approved-design controls continued directly. In the separate timing diagnostic Matt inspected each first jar before the next seal was picked up. Its independent visual note led Astra to inspect both designs before continuing on the original and new starts. On approved designs it also inspected both unnecessarily. Each condition ran once; transfer kept the jar task and motor interface."
    assert diagnostic_scores == {
        "recall": dict(completed=True, both_before=True, matched=True),
        "transfer": dict(completed=True, both_before=True, matched=True),
        "approved": dict(completed=True, both_before=True, matched=False),
    }, diagnostic_scores
    doc = dict(
        description=desc,
        executive={
            "recall": "The original note reproduced Matt’s after-second checks in both batches. The earlier demonstration yielded two on-time checks.",
            "transfer": "On two new designs the notes reproduced their respective timings; empty memory skipped inspection.",
            "negative-control": "The original note skipped checks on approved designs. The earlier-demonstration note still triggered both checks.",
        },
        timing_diagnostic=dict(
            plan=frozen, note=newnote, review=review, outcomes=diagnostic_scores
        ),
        results=results,
        note=note,
        visual_audit=audit,
        episodes=entries,
        excluded_engineering=exclusions,
        pairs=pairs,
        overview_slugs=[
            "jars-teach-empty",
            "jars-recall-note",
            "jars-transfer-note",
            "jars-approved-note",
        ],
        sources={
            rel(p): sha(p)
            for p in sorted(
                [
                    *ROOT.glob("tools/accessible_jars*.py"),
                    *ROOT.glob("visual_prefs/accessible_jars*.py"),
                ]
            )
        },
    )
    save(OUT / "manifest.json", doc)
    print(
        len(entries),
        "canonical films",
        len(exclusions),
        "excluded diagnostics",
        len(pairs),
        "verified packet pairs",
    )


if __name__ == "__main__":
    main()
