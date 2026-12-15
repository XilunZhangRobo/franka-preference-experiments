"""Replay the archived watering-can program twice without calling a model.

From the checkout: MUJOCO_GL=egl .venv/bin/python -m tools.multistep_photo_replay
"""

import json
from pathlib import Path
from unittest.mock import patch

from tools.single_franka_program import main as replay
from visual_prefs import native_photo
from visual_prefs.interaction_study import load, save, sha
from visual_prefs.scene import fmt

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "runs/native-single-program-v1"
OUT = ROOT / "runs/multistep-photo-replay"


def audit_archive(archive=ARCHIVE):
    model = archive / "model"
    (session,) = [p for p in (model / "session").iterdir() if p.is_dir()]
    (attempt,) = session.glob("attempt-*")
    request = load(session / "request.json")
    header, instruction, context = (session / "prompt.txt").read_text().splitlines()
    assert header == (
        "Use only the supplied images, conversation, and text. Do not use tools. "
        "Reply only with the requested JSON object."
    )
    assert instruction == request["instruction"] == load(archive / "plan.json")["instruction"]
    assert json.loads(context) == request["context"] == load(archive / "plan.json")["context"]
    assert set(request["context"]) == {
        "command",
        "personal_note",
        "bounds_min_max",
        "current_gripper_state",
    }
    argv = load(attempt / "argv.json")
    attached = [argv[i + 1] for i, arg in enumerate(argv) if arg == "-i"]
    packet = request["images"]
    assert attached == [entry["file"] for entry in packet]
    hashes = [sha(archive / "images" / name) for name in ("metric.jpg", "agent.jpg")]
    assert hashes == [sha(session / name) for name in attached]
    assert hashes == [e["sha256"] for e in packet] == load(model / "input.json")["hashes"]
    assert request["previous_thread_id"] is None and request["persistent"] is False
    assert "--ephemeral" in argv and "--ignore-user-config" in argv
    assert argv[argv.index("-s") + 1] == "read-only"
    assert 'web_search="disabled"' in argv and "project_doc_max_bytes=0" in argv
    disabled = [argv[i + 1] for i, arg in enumerate(argv) if arg == "--disable"]
    assert {"shell_tool", "unified_exec", "plugins", "multi_agent", "memories"} <= set(disabled)
    events = [json.loads(line) for line in (attempt / "events.jsonl").read_text().splitlines()]
    assert [e["type"] for e in events] == [
        "thread.started",
        "turn.started",
        "item.completed",
        "turn.completed",
    ]
    item = events[2]["item"]
    assert item["type"] == "agent_message"
    reply = json.loads(item["text"])
    assert reply == load(model / "reply.json") == load(attempt / "result.json")["reply"]
    assert reply == load(attempt / "reply.txt")
    assert reply["program"] == (archive / "maneuver.py").read_text()
    return dict(
        camera_order=["metric", "agent"],
        image_sha256=hashes,
        argv=argv,
        event_types=[e["type"] for e in events],
        recorded_tool_calls=0,
        prompt_sha256=sha(session / "prompt.txt"),
        working_directory_evidence="Adapter source creates a temporary working directory, copies the two images there, and passes the prompt on stdin. The historical OS working directory and filesystem reads were not independently traced.",
        program_sha256=sha(archive / "maneuver.py"),
    )


def main():
    report = {"archive": audit_archive()}
    source = ARCHIVE / "maneuver.py"
    build_photo = native_photo.build
    for name in ("original", "translated"):

        def scene(phase, seed):
            prepared = build_photo(phase, seed)
            print_body = prepared[0].props["print"]
            x, y, z = map(float, print_body.get("pos").split())
            if name == "translated":
                y = -0.170
                print_body.set("pos", fmt((x, y, z)))
            report[name] = {"print_origin_m": [x, y, z]}
            return prepared

        with patch.object(native_photo, "build", scene):
            replay(OUT / name, source)
        result = load(OUT / name / "result.json")
        report[name].update(
            result["measures"],
            sensor_reads=len(result["samples"]),
            motion_count=len(result["motion"]),
            program_error=result["error"],
        )
    original = load(OUT / "original/result.json")
    translated = load(OUT / "translated/result.json")
    report["original_equals_archived_result"] = original == load(ARCHIVE / "result.json")
    report["same_sampled_depths"] = original["samples"] == translated["samples"]
    report["same_commanded_waypoints"] = [p["command"] for p in original["motion"]] == [
        p["command"] for p in translated["motion"]
    ]
    save(OUT / "audit.json", report)


if __name__ == "__main__":
    main()
