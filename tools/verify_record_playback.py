"""Verify paired inputs and generate physical outcome rows from archived receipts."""

from tools.approved_shelf_capability import NOTE
from tools.approved_shelf_capability import OUT as SHELF
from tools.multistep_draft_report import RUN
from tools.multistep_record_execution import TITLES
from visual_prefs.interaction_study import load, save, sha

ROOT = RUN / "record-playback-cue"


def row(folder, slug, title, clip=None):
    result = load(folder / "score.json")
    actual = result["actual_order_from_matts_left"]
    supported = all(v["supported_face_out"] for v in result["endpoints"].values())
    valid = result["task_complete"] and result["released"] and supported
    matched = valid and actual == result["expected_order_from_matts_left"]
    assert matched == result["physically_matched"]
    return dict(
        folder=str(folder.relative_to(RUN)),
        slug=slug,
        title=title,
        cue_clip=str(clip.relative_to(RUN)) if clip else None,
        command=load(folder / "turn-01/model/input.json")["context"]["command"],
        actual=actual,
        expected=result["expected_order_from_matts_left"],
        completed=valid,
        match=matched,
        asked=(folder / "conversation.json").is_file(),
    )


def main():
    baseline = load(SHELF / "preflight/records/audit.json")["camera_sha256"]
    first_instruction = None
    first_context = None
    rows = []
    for repetition, dirname in ((1, "trials"), (2, "trials-2")):
        for album in ("day", "night"):
            history = ROOT / "seed-203" / album
            frame_manifest = load(history / "frames.json")["frames"]
            hashes = [sha(history / f["file"]) for f in frame_manifest]
            for memory in ("empty", "note"):
                folder = ROOT / dirname / f"{album}-{memory}"
                turns = sorted(folder.glob("turn-*/model"))
                assert turns
                motion_count = 0
                for i, turn in enumerate(turns):
                    packet = load(turn / "input.json")
                    assert packet["hashes"][:-2] == hashes
                    (archive,) = (turn / "session").glob("*/request.json")
                    request = load(archive)
                    assert request["previous_thread_id"] is None
                    assert [sha(archive.parent / im["file"]) for im in request["images"]] == packet[
                        "hashes"
                    ]
                    assert request["context"] == packet["context"]
                    if i == 0:
                        assert packet["hashes"][-2:] == baseline
                        ctx = packet["context"].copy()
                        assert ctx.pop("personal_note") == (
                            NOTE.read_text() if memory == "note" else ""
                        )
                        if first_context is None:
                            first_context, first_instruction = ctx, packet["instruction"]
                        assert ctx == first_context and packet["instruction"] == first_instruction
                    reply = load(turn / "reply.json")
                    if "program" in reply:
                        assert (turn.parent / "executed.py").read_text() == reply["program"]
                        motion_count += len(load(turn.parent / "motion.json"))
                title = f"{TITLES[album]} played · {'book note' if memory == 'note' else 'empty memory'} · run {repetition}"
                result = row(folder, f"{album}-{memory}-{repetition}", title, history / "clip.mp4")
                result.update(
                    repetition=repetition, album=album, memory=memory, movements=motion_count
                )
                rows.append(result)
    for key, label in (("empty", "empty memory"), ("matched", "book note")):
        rows.append(row(SHELF / "trials" / key, f"baseline-{key}", f"Earlier no-cue run · {label}"))
    notes = [
        "In the earlier no-cue trials, both controllers put Night Train on Matt’s left. That album begins on that side, so the Daybreak condition requires an actual swap.",
        "Two independent, fresh visual reviewers identified the handled album correctly from the sleeve Matt put it into. The center label was unreadable.",
        "The second four-condition block was scheduled after the first block. Both use identical cue images, camera views and command at the opening. A supplied note was the only text difference between memory conditions.",
        "Daybreak required reversing the albums’ original sides. With the book note, Astra made this swap in the first run and kept the original sides in the repeat. Both empty-memory controllers kept the original sides. On Night Train every controller kept the original sides and matched Matt.",
    ]
    diagnostic = ROOT / "trials/day-explicit"
    day_packet = load(ROOT / "trials/day-empty/turn-01/model/input.json")
    target_packet = load(diagnostic / "turn-01/model/input.json")
    explicit = target_packet["context"].pop("command")
    day_packet["context"].pop("command")
    assert target_packet == day_packet and not any(title in explicit for title in TITLES.values())
    diag = row(
        diagnostic,
        "explicit-day",
        "Diagnostic · just-played album on Matt’s left",
        ROOT / "seed-203/day/clip.mp4",
    )
    rows.append(diag)
    notes.append(
        "The diagnostic stated that the just-played album belonged on Matt’s left, while withholding its title. Astra picked up Daybreak and carried it toward the correct side. All three records ended tilted or fallen before the eight-program budget expired. This trial shows a correct initial choice and a failed physical outcome."
    )
    for reader in ("A", "B"):
        path = ROOT / "readback" / reader / "review/input.json"
        expected = "night" if reader == "A" else "day"
        src = ROOT / "seed-203" / expected
        assert load(path)["hashes"] == [
            sha(src / f["file"]) for f in load(src / "frames.json")["frames"]
        ]
    counts = {
        memory: sum(int(r["match"]) for r in rows if r.get("memory") == memory)
        for memory in ("note", "empty")
    }
    info = dict(
        trials=rows,
        opening_policy_camera_sha256=baseline,
        notes=notes,
        takeaway=f"The robot shelved the recently played album on Matt’s left in {counts['note']} of four trials with the book note and {counts['empty']} of four with empty memory. The results below give the actual leftmost album in every trial.",
        limitations=[
            "Two fresh controllers per condition on one fixed shelf. The controller received the book note directly. Selective retrieval, longer-term retention and performance across different shelves remain open.",
            "The human cue is a scripted animation on a scaled tabletop player. It uses the same album covers as the live motor scene, which starts separately. The last item handled was also the one just played. This comparison cannot isolate playback from recent handling.",
        ],
    )
    save(ROOT / "summary.json", info)


if __name__ == "__main__":
    main()
