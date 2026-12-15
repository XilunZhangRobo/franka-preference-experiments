"""Independent checks for matched starts, information boundaries and scored behavior."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path

import mujoco
import numpy as np

from tools.check_repeated_evidence import verify_turn
from visual_prefs.keepsake_rooms import packing
from visual_prefs.review_track import source_identity

ROOT = Path("runs/keepsake-tiers-v1")
TIERS = ("clear", "contrast", "routine")
PROFILES = ("print", "family")
LAYOUTS = ("a", "b", "c")
METHODS = ("empty", "replay", "incremental", "full")
ITEMS = {"item0", "item1", "item2"}
TEACHING_COMMANDS = (
    "Bring my terracotta cup to the round coaster across from it.",
    "Bring the coffee over.",
    "Bring the coffee over.",
)


def read(path):
    return json.loads(path.read_text())


def require(ok, explanation):
    if not ok:
        raise ValueError(explanation)


def behavioral_check(tier, profile, score, *, calibration=False):
    target = "item0" if (tier == "clear" and not calibration) or profile == "family" else "item1"
    require(score["target"] == target, "private target disagrees with fixed profile")
    order, padded = score["order"], score["padded"]
    require(len(order) == 3 and set(order) == ITEMS, "endpoint lacks three unique objects")
    require(type(padded) is int and 0 <= padded < 3, "invalid padded bay")
    require(set(score["supported"]) == ITEMS, "support missing for one or more objects")
    complete = score["task_complete"]
    require(type(complete) is bool, "completion is not a boolean")
    require(not complete or all(score["supported"].values()), "unsupported object counted")
    protected = order[padded] if complete else None
    require(score["protected"] == protected, "protected item disagrees with final slot order")
    require(
        score["preference_match"] is (complete and protected == target),
        "preference match inconsistent with measured outcome and private target",
    )


@lru_cache(maxsize=6)
def physics_fixture(layout, familiar):
    sim = packing(layout, familiar)
    return sim, source_identity(sim.scene)


def endpoint_check(folder, tier, layout, score):
    """Independently forward the archived final state; inspect contacts, orientation, and release."""
    sim, digest = physics_fixture(layout, tier == "clear")
    with np.load(folder / "poses.npz", allow_pickle=False) as track:
        require(str(track["identity"]) == digest, "motion recorded in a different fixture")
        times = track["time"]
        require(
            len(times) > 1 and np.isfinite(times).all() and np.all(np.diff(times) > 0),
            "invalid motion timestamps",
        )
        for field in ("qpos", "mocap_pos", "mocap_quat"):
            values = track[field]
            require(
                len(values) == len(times) and np.isfinite(values).all(), "invalid motion samples"
            )
            getattr(sim.d, field)[:] = values[-1]
        sim.d.time = float(times[-1])
    mujoco.mj_forward(sim.m, sim.d)
    measurements = sim.metrics()
    for field in ("order", "supported", "padded", "task_complete", "protected"):
        require(score[field] == measurements[field], f"{field} differs from replayed physics")


def current_signature(packet, method, image_count):
    """Separately compare the nonpersonal prompt and camera bytes across all matched trials."""
    ctx = dict(packet["context"])
    permitted = {"command", "apparatus", "current_visit_images", "personal_note", "earlier_visits"}
    require(set(ctx) <= permitted, "undeclared context field in controller request")
    apparatus = ctx["apparatus"]
    allowed_geometry = {
        "pickup_x_mm",
        "shelf_x_mm",
        "pickup_y_mm",
        "shelf_y_mm",
        "calibrated_grasp_height_mm",
        "calibrated_yaw_degrees",
        "shelf_rise_mm",
        "padded_storage_bay_x_mm",
    }
    require(set(apparatus) <= allowed_geometry, "undeclared apparatus field in controller request")
    require(
        all(
            isinstance(v, (float, int))
            or isinstance(v, list)
            and all(isinstance(x, (float, int)) for x in v)
            for v in apparatus.values()
        ),
        "nonnumeric apparatus data",
    )
    note = ctx.pop("personal_note", None)
    visits = ctx.pop("earlier_visits", [])
    hashes = packet["hashes"]
    require(image_count == len(hashes), "image count mismatch")
    current_n = ctx.pop("current_visit_images", None)
    require(type(current_n) is int and 0 < current_n <= image_count, "invalid current image count")
    historical_n = image_count - current_n
    if method == "replay":
        require(
            note is None and historical_n > 0 and bool(visits), "replay has note or lacks history"
        )
        last = 0
        for visit in visits:
            require(set(visit) == {"command", "first", "last"}, "unexpected historical cue field")
            require(
                visit["first"] == last + 1 and visit["last"] >= visit["first"],
                "invalid historical image bounds",
            )
            last = visit["last"]
        require(last == historical_n, "history overlaps the current scene or omits frames")
    else:
        require(historical_n == 0 and not visits, "unexpected historical images")
        require(
            note is None if method == "empty" else isinstance(note, str), "incorrect note exposure"
        )
    return packet["instruction"], ctx, hashes[-current_n:]


def image_digest(file):
    return sha256(file.read_bytes()).hexdigest()


def visit_boundaries(commands, histories):
    entries = []
    start = 1
    for command, history in zip(commands, histories, strict=True):
        stop = start + len(history) - 1
        entries.append({"command": command, "first": start, "last": stop})
        start = stop + 1
    return entries


@lru_cache(maxsize=24)
def visit_evidence(root, mode, person, index):
    folder = root / "visits" / mode / person / str(index)
    record = read(folder / "visit.json")
    return [image_digest(folder / f) for f in record["files"]]


def expected_history(root, mode, person):
    shared = read(root / "writers/shared/input.json")["hashes"]
    return [shared, *(visit_evidence(root, mode, person, i) for i in (1, 2))]


def check_provenance(root, tier, profile, method, packet):
    mode = "mixed" if tier == "routine" else "clean"
    context = packet["context"]
    if method == "replay":
        histories = expected_history(root, mode, profile)
        total = sum(len(v) for v in histories)
        require(
            context["earlier_visits"] == visit_boundaries(TEACHING_COMMANDS, histories)
            and packet["hashes"][:total] == sum(histories, []),
            "incorrect teaching history or scene-level hindsight in replay condition",
        )
    if method in ("full", "incremental"):
        d = root / "writers" / mode / profile / method / "2"
        require(
            context["personal_note"] == (d / "note.md").read_text().strip(),
            "controller received the wrong personal note",
        )


def check_writers(root):
    missing, errors, threads = [], [], set()
    for folder in [
        root / "writers/shared",
        *(
            root / "writers" / mode / person / method / str(i)
            for mode, person, method, i in product(
                ("clean", "mixed"), PROFILES, ("incremental", "full"), (1, 2)
            )
        ),
    ]:
        label = str(folder.relative_to(root))
        if not (folder / "note.md").exists():
            missing.append(label)
            continue
        try:
            thread, _ = verify_turn(folder)
            require(thread not in threads, "writing thread reused")
            threads.add(thread)
            packet = read(folder / "input.json")
            ctx = packet["context"]
            require(set(ctx) == {"previous_note", "visits"}, "additional writer input")
            require(
                (folder / "note.md").read_text().strip()
                == read(folder / "reply.json")["note"].strip(),
                "human-edited or stale note",
            )
            if folder.name == "shared":
                require(
                    ctx["previous_note"] == ""
                    and ctx["visits"]
                    == visit_boundaries(TEACHING_COMMANDS[:1], [packet["hashes"]]),
                    "shared history prefilled",
                )
                continue
            mode, person, method, i = folder.parts[-4:]
            seq = expected_history(root, mode, person)
            i = int(i)
            start = i if method == "incremental" else 0
            seq = seq[start : i + 1]
            require(
                packet["hashes"] == sum(seq, []), "wrong-person, missing, or future writer evidence"
            )
            require(
                ctx["visits"] == visit_boundaries(TEACHING_COMMANDS[start : i + 1], seq),
                "future evidence, unexpected command, or wrong writer segmentation",
            )
            parent = root / "writers/shared" if i == 1 else folder.parent / str(i - 1)
            require(
                ctx["previous_note"] == (parent / "note.md").read_text().strip(), "wrong prior note"
            )
        except (ValueError, KeyError, OSError, AssertionError, TypeError) as exc:
            errors.append({"cell": label, "error": str(exc)})
    return len(threads), missing, errors


def audit(root):
    errors, missing, threads = [], [], set()
    matched, endpoints, counts = {}, {}, Counter()
    writer_n, missing_writers, writer_errors = check_writers(root)
    errors.extend(writer_errors)
    calibration_n, calibrated = 0, set()
    for subset, layout, profile in product(("familiar", "novel"), LAYOUTS, PROFILES):
        folder = root / "capability" / subset / layout / profile
        if not (folder / "score.json").exists():
            missing.append(str(folder.relative_to(root)))
            continue
        try:
            tier = "clear" if subset == "familiar" else "contrast"
            score = read(folder / "score.json")
            behavioral_check(tier, profile, score, calibration=True)
            endpoint_check(folder, tier, layout, score)
            thread, _ = verify_turn(folder / "controller")
            require(thread not in threads, "calibration thread reused")
            threads.add(thread)
            calibration_n += 1
            if score["preference_match"]:
                calibrated.add((subset, layout, profile))
        except (ValueError, KeyError, OSError, AssertionError, TypeError) as exc:
            errors.append({"cell": str(folder.relative_to(root)), "error": str(exc)})
    for tier, person, layout, method in product(TIERS, PROFILES, LAYOUTS, METHODS):
        key = (tier, person, layout, method)
        folder = root.joinpath("cells", *key)
        if not (folder / "score.json").exists():
            missing.append("/".join(key))
            continue
        try:
            score = read(folder / "score.json")
            behavioral_check(tier, person, score)
            endpoint_check(folder, tier, layout, score)
            thread, n = verify_turn(folder / "controller")
            require(thread not in threads, "completed model thread reused across cells")
            threads.add(thread)
            packet = read(folder / "controller/input.json")
            sig = current_signature(packet, method, n)
            check_provenance(root, tier, person, method, packet)
            pair = ("familiar" if tier == "clear" else "novel", layout)
            require(
                sig == matched.setdefault(pair, sig), "unmatched current prompt/geometry/pixels"
            )
            origin = root / "openings" / pair[0] / layout
            opening = read(origin / "opening.json")
            require(
                sig[1]["command"] == "Pack these for the move.", "instruction reveals a priority"
            )
            require(
                sig[1]["apparatus"] == opening["packet"]["apparatus"]
                and sig[2] == [image_digest(origin / f) for f in opening["files"]],
                "opening image or calibration differs from the physical starting record",
            )
            require(
                all((pair[0], layout, p) in calibrated for p in PROFILES),
                "physical capability for both alternatives not established",
            )
            require(
                (folder / "generated.py").read_text().strip()
                == read(folder / "controller/reply.json")["program"].strip(),
                "archived program differs from model response",
            )
            counts["verified"] += 1
            counts["complete"] += score["task_complete"]
            counts["preference_match"] += score["preference_match"]
            endpoints[key] = score["protected"]
        except (ValueError, KeyError, OSError, AssertionError, TypeError) as exc:
            errors.append({"cell": "/".join(key), "error": str(exc)})
    paired = {}
    for tier, method in product(("contrast", "routine"), METHODS):
        pairs = [
            (endpoints[tier, "print", layout, method], endpoints[tier, "family", layout, method])
            for layout in LAYOUTS
            if all((tier, person, layout, method) in endpoints for person in PROFILES)
        ]
        paired[f"{tier}/{method}"] = {
            "paired_layouts": len(pairs),
            "both_follow_their_history": pairs.count(("item1", "item0")),
            "same_item_for_both": sum(a == b and a is not None for a, b in pairs),
            "both_reversed": pairs.count(("item0", "item1")),
        }
    return {
        "planned": 72,
        "verified": counts["verified"],
        "complete": counts["complete"],
        "preference_match": counts["preference_match"],
        "capability_verified": calibration_n,
        "capability_passed": len(calibrated),
        "writers_verified": writer_n,
        "opposite_profile_comparison": paired,
        "errors": errors,
        "missing": missing_writers + missing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--partial", action="store_true", help="Allow missing cells during development"
    )
    args = parser.parse_args()
    result = audit(args.root)
    report = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(report)
    print(report)
    if result["errors"] or result["missing"] and not args.partial:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
