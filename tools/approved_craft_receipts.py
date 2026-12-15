"""Check the archived Astra programs and summarize the physical craft trials."""

import json
from pathlib import Path

from visual_prefs.interaction_study import sha

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/approved-capability"


def load(path):
    return json.loads(path.read_text())


def audit(folder):
    decisions = []
    for t in sorted(folder.glob("turn-*")):
        inp = load(t / "model/input.json")
        packet = load(t / "model/reply.json")
        (request,) = list((t / "model/session").glob("*/request.json"))
        manifest = load(request)
        assert inp["hashes"] == [sha(t / "before" / name) for name in ("metric.jpg", "agent.jpg")]
        assert inp["hashes"] == [sha(request.parent / f["file"]) for f in manifest["images"]]
        assert (
            inp["instruction"] == manifest["instruction"] and inp["context"] == manifest["context"]
        )
        events = [
            json.loads(line)
            for line in (request.parent / "attempt-1/events.jsonl").read_text().splitlines()
        ]
        messages = [e["item"] for e in events if e.get("type") == "item.completed"]
        assert all(
            item["type"] in ("reasoning", "agent_message")
            or (
                item["type"] == "error"
                and "Falling back from WebSockets to HTTPS" in item["message"]
            )
            for item in messages
        )
        assert (
            json.loads([item for item in messages if item["type"] == "agent_message"][-1]["text"])
            == packet
        )
        code = t / "executed.py"
        if "program" in packet:
            assert code.read_text() == packet["program"]
        motion = t / "motion.json"
        decisions.append(
            dict(
                turn=t.name,
                image_sha256=inp["hashes"],
                reply_sha256=sha(t / "model/reply.json"),
                executed_source_sha256=sha(code) if code.exists() else None,
                moves=len(load(motion)) if motion.exists() else 0,
            )
        )
    return dict(
        run=str(folder.relative_to(ROOT)),
        decisions=decisions,
        move_count=sum(t["moves"] for t in decisions),
        result=load(folder / "program-result.json"),
        clip=str((folder / "execution.mp4").relative_to(ROOT)),
    )


def main():
    reports = {}
    for f in ("fabrics", "preserves"):
        for key in ("cold", "explicit") + (("board-only", "cover-only") if f == "fabrics" else ()):
            d = ROOT / "runs/multistep-cold-motor" / f if key == "cold" else BASE / f / key
            reports[f"{f}/{key}"] = dict(
                audit=audit(d), score=load(BASE / f / (key + "-score.json"))
            )
    for key in ("cold", "explicit", "cover-only", "board-only"):
        check = load(BASE / "fabrics" / (key + "-terminal-check.json"))
        report = reports["fabrics/" + key]
        assert report["score"]["board_supported"] == check["board_supported"]
        assert report["score"]["final_ticket_fabric_px"] == check["final_ticket_fabric_px"]
        report["score"]["final_ticket_coverage_fraction"] = check["final_ticket_coverage_fraction"]
        terminal = load(ROOT / report["audit"]["run"] / "terminal-props.json")
        report["score"]["final_board_up_axis_z"] = [
            terminal[f"sample{i}"]["up_axis_z"] for i in range(2)
        ]
    for phase in ("transfer", "exception"):
        hashes = []
        for d in sorted((BASE / "preserves" / ("invitation-" + phase)).iterdir()):
            if not (d / "physical-score.json").exists():
                continue
            record = audit(d)
            hashes.append(record["decisions"][0]["image_sha256"])
            reports[f"invitation-{phase}/{d.name}"] = dict(
                audit=record, score=load(d / "physical-score.json"), design=load(d / "design.json")
            )
        assert all(h == hashes[0] for h in hashes)
    result = dict(
        trials=reports,
        limitations=[
            "One independently sampled trajectory per condition and layout; no estimated population success rate.",
            "The matched invitation note was authored by the experimenter. The historical jar note only suggests using a finished jar as a label-placement guide.",
            "Automatic approval review declined the historical-note invitation transfer because permission to send this local note to Astra was unclear; it was not attempted again.",
            "The fabric audit samples Matt's camera every 50 ms. Its segmentation checks visibility of the printed band rather than character recognition.",
            "Jar inspection verifies physical presentation and a low-speed hold; this fixture supplies no separate human acknowledgement signal.",
        ],
    )
    (BASE / "craft-receipts.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
