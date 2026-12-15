"""Compare the factual first model packets for the paired accessible teaching replays."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text())


def first_request(folder):
    (path,) = folder.glob("session/*/request.json")
    request = load(path)
    for im in request["images"]:
        if hashlib.sha256((path.parent / im["file"]).read_bytes()).hexdigest() != im["sha256"]:
            raise ValueError(f"Modified image in {path}")
    results = sorted(path.parent.glob("attempt-*/result.json"))
    return request, load(results[-1])["thread_id"]


def verify(base, recall, note):
    a, thread_a = first_request(base)
    b, thread_b = first_request(recall)
    if a["context"].get("personal_note") or b["context"]["personal_note"] != note.read_text():
        raise ValueError(f"Unexpected supplied memory in {recall}")
    for k in ("context", "instruction", "images", "model"):
        x, y = a[k], b[k]
        if k == "context":
            x, y = [{i: v for i, v in entry.items() if i != "personal_note"} for entry in (x, y)]
        if x != y:
            raise ValueError(f"Paired {k} differs at {recall}")
    if thread_a == thread_b or a["previous_thread_id"] or b["previous_thread_id"]:
        raise ValueError("Expected independent controller threads")
    return dict(
        teaching=str(base.relative_to(ROOT)),
        recall=str(recall.relative_to(ROOT)),
        note=str(note.relative_to(ROOT)),
        same_command_and_interface=True,
        image_sha256=[im["sha256"] for im in a["images"]],
        teaching_thread=thread_a,
        recall_thread=thread_b,
    )


if __name__ == "__main__":
    runs = ROOT / "runs"
    shelf = runs / "accessible_shelf/trials"
    board = runs / "accessible-game/code"
    fabric = runs / "accessible_fabric"
    result = {
        "shelf": verify(
            shelf / "books-203-teach/controller",
            shelf / "books-203-matched/controller",
            shelf / "books-203-teach/learned-note.md",
        ),
        "game": verify(
            board / "teach-83-empty/policy", board / "recall-83-matched/policy", board / "note.txt"
        ),
        "fabric": verify(
            fabric / "trials/teach-empty/turn-01",
            fabric / "trials/recall-note/turn-01",
            fabric / "teaching-note.md",
        ),
    }
    (runs / "accessible-recall.json").write_text(json.dumps(result, indent=2) + "\n")
