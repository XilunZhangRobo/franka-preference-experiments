"""Check that published study counts can be traced back to saved model turns."""

import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlparse

from tools.repeated_five_report import REVIEW_DIRS, ROOT
from visual_prefs.interaction_study import save


def read(p):
    return json.loads(p.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_turn(folder):
    expected = read(folder / "input.json")
    delivered = read(folder / "reply.json")
    for path in sorted((folder / "session").glob("*/request.json")):
        req = read(path)
        if req["model"] != "gpt-6.2-astra" or req["persistent"] or req["previous_thread_id"]:
            raise ValueError(f"Unexpected model or conversation history at {path}")
        if req["instruction"] != expected["instruction"] or req["context"] != expected["context"]:
            continue
        hashes = [im["sha256"] for im in req["images"]]
        if hashes != expected["hashes"]:
            continue
        for im in req["images"]:
            if im["sha256"] != digest(path.parent / im["file"]):
                raise ValueError(f"Camera image mismatch at {path}")
        for completion in sorted(path.parent.glob("attempt-*/result.json")):
            result = read(completion)
            if result["reply"] == delivered:
                events = [
                    json.loads(line)
                    for line in (completion.parent / "events.jsonl").read_text().splitlines()
                ]
                starts = [e["thread_id"] for e in events if e["type"] == "thread.started"]
                items = [e["item"] for e in events if e["type"] == "item.completed"]
                if any(i["type"] not in ("reasoning", "agent_message", "error") for i in items):
                    raise ValueError(f"Unexpected model tool use at {completion}")
                answers = [i["text"] for i in items if i["type"] == "agent_message"]
                if not answers or not any(e["type"] == "turn.completed" for e in events):
                    raise ValueError(f"Incomplete model events at {completion}")
                reply = json.loads(
                    answers[-1].strip().removeprefix("```json").removesuffix("```").strip()
                )
                if reply != delivered or starts != [result["thread_id"]]:
                    raise ValueError(f"Result disagrees with model events at {completion}")
                return starts[0], len(hashes)
    raise ValueError(f"No matching completed turn for {folder}")


class Links(HTMLParser):
    def handle_starttag(self, tag, attrs):
        for key, val in attrs:
            if key not in ("href", "src") or not val or val.startswith("#"):
                continue
            target = ROOT / unquote(urlparse(val).path)
            if not target.is_file():
                raise FileNotFoundError(target)


def verify_films(family):
    """Check final review films against the exact measured simulator track."""
    verified = 0
    for manifest in family.rglob("render.json"):
        if manifest.parent.name not in REVIEW_DIRS:
            continue
        data = read(manifest)
        source = Path(data["simulator_source"])
        movie = manifest.parent / "review.mp4"
        if (
            data["renderer"] != "Blender Cycles"
            or digest(movie) != data["film_sha256"]
            or digest(source) != data["source_archive_sha256"]
            or source.resolve().parent != manifest.parent.parent.resolve()
        ):
            raise ValueError(f"Review film does not match the measured trial at {manifest}")
        verified += 1
    return verified


def verify_matched_starts(root):
    """Compare the first decision on each held-out layout across all notes."""
    names = {
        "books": "controller/input.json",
        "coffee": "model/input.json",
        "fabric": "turn-01/policy/input.json",
        "jars": "controller-1/input.json",
        "game": "policy/input.json",
    }
    suffix = names[root.name]
    by_layout = {}
    for packet in (root / "probes").glob(f"**/{suffix}"):
        start = packet.parents[len(Path(suffix).parts) - 1]
        if not (packet.parent / "reply.json").is_file():
            continue
        data = read(packet)
        context = {k: v for k, v in data["context"].items() if k != "personal_note"}
        info = (data["instruction"], context, data["hashes"])
        if start.name in by_layout and by_layout[start.name][0] != info:
            raise ValueError(f"Different camera, command or apparatus for matched start at {start}")
        by_layout.setdefault(start.name, (info, []))[1].append(str(start.relative_to(root)))
    return {layout: values[1] for layout, values in sorted(by_layout.items())}


def main():
    unique = set()
    summary = {}
    for family in ("books", "coffee", "fabric", "jars", "game"):
        images = turns = 0
        for response in sorted((ROOT / family).rglob("reply.json")):
            thread, n = verify_turn(response.parent)
            if thread in unique:
                raise ValueError("Duplicate model turn counted twice")
            unique.add(thread)
            images += n
            turns += 1
        summary[family] = dict(
            verified_model_turns=turns,
            verified_input_images=images,
            verified_review_films=verify_films(ROOT / family),
            verified_same_start=verify_matched_starts(ROOT / family),
        )
    Links().feed((ROOT / "index.html").read_text())
    save(ROOT / "evidence-check.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
