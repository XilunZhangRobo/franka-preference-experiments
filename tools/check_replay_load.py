"""Audit delivered visual histories, ground truth, and independently replay one policy per task."""

import argparse
import subprocess
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from tools.check_repeated_evidence import verify_turn
from tools.four_decisions import ROOT as BENCH
from tools.packing_memory_trial import ROOT as PACKING
from tools.replay_load import BLOCKS, LOADS, ROOT, TASKS, current, execute, target
from tools.replay_load_positions import DEST as RANDOM_RUN
from tools.replay_load_positions import LEVELS, schedule
from visual_prefs.interaction_study import load, save, sha


def verify_bank():
    visits = {}
    for path in sorted((ROOT / "visits").glob("*/visit.json")):
        entry = load(path)
        image = path.with_name("visit.jpg")
        assert sha(image) == entry["image"]
        with Image.open(image) as im:
            assert im.size == (768, 576)
        if "seed" in entry:
            assert entry["robot_choice"] != entry["expected"]
            assert entry["response_frames"] > 2 and entry["actions"][0][0] == "robot"
            assert all(entry["actions"][i][0].startswith("human") for i in (1, 2))
            assert entry["indices"] == sorted(set(entry["indices"]))
        else:
            assert entry["original_hashes"] == [sha(Path(p)) for p in entry["files"]]
        visits[path.parent.name] = entry
    return visits


def capability(t):
    """Same public transfer cameras as the previous explicitly instructed motor controls."""
    _, frames, _ = current(t)
    for p in ("a", "b"):
        if t == "packing":
            person = "family" if p == "a" else "print"
            folder = PACKING / "west/capability" / person
            score = load(folder / "physical.json")
            assert score["task_complete"] and score["protected"] == target(t, p)
            packet = folder / "model/input.json"
        else:
            folder = BENCH / t / "controls/contrast" / p / "explicit"
            score = load(folder / "score.json")
            assert score["task_complete"] and score["choice"] == target(t, p)
            packet = folder / "controller/input.json"
        assert [sha(f) for f in frames] == load(packet)["hashes"]


def check(final=False, replay=False):
    visits = verify_bank()
    threads, backgrounds, outcomes = set(), {}, {}
    samples = Counter()
    for t in TASKS:
        capability(t)
    for path in sorted((ROOT / "trials").glob("*/*/*/*/score.json")):
        folder = path.parent
        t, d, b, p = folder.parts[-4:]
        result, manifest = load(path), load(folder / "manifest.json")
        assert (t, d, b, p) == tuple(result[k] for k in ("task", "dose", "block", "profile"))
        order = manifest["order"]
        controls = d in ("cold", "background")
        n = {"cold": 0, "background": 100}.get(d)
        if n is None:
            n = int(d)
        assert len(order) == n + int(not controls)
        assert len({visits[k]["image"] for k in order}) == len(order)
        other = list(order)
        if not controls:
            pos = {"early": 0, "middle": n // 2, "late": n}[b]
            assert other.pop(pos) == f"{t}-{p}"
        assert all(k not in (f"{t}-a", f"{t}-b") for k in other)
        assert other == backgrounds.setdefault((t, b, n), other)
        assert manifest["goal"] == {name: target(t, name) for name in ("a", "b")}
        ctx, here, instruction = current(t)
        if order:
            ctx["earlier_visits"] = [
                dict(command=visits[k]["command"], first=i, last=i) for i, k in enumerate(order, 1)
            ]
        packet = load(folder / "controller/input.json")
        hashes = [visits[k]["image"] for k in order] + [sha(f) for f in here]
        assert packet == {"instruction": instruction, "context": ctx, "hashes": hashes}
        assert manifest["hashes"] == hashes
        thread, count = verify_turn(folder / "controller")
        assert thread not in threads and thread == result["thread"]
        assert count == result["images"] == len(hashes) and result["tokens"] > 0
        threads.add(thread)
        answer = load(folder / "controller/reply.json")
        code = folder / "generated.py"
        if code.exists():
            assert code.read_text() == answer["program"] + "\n"
        physical = result["physical"]
        if physical["task_complete"]:
            assert code.is_file() and (folder / "execution.mp4").stat().st_size > 500
        outcomes[t, d, b, p] = (physical["task_complete"], physical["choice"])
        samples[d] += 1
    for t in TASKS:
        for b in BLOCKS:
            prefix = []
            for n in sorted({k[2] for k in backgrounds if k[:2] == (t, b)}):
                longer = backgrounds[t, b, n]
                assert longer[: len(prefix)] == prefix
                prefix = longer
    tested = sorted({int(d) for d in samples if d.isdigit()})
    if final:
        assert set(LOADS) <= set(tested)
        assert samples["cold"] == samples["background"] == len(TASKS) * len(BLOCKS)
        assert all(samples[str(n)] == len(TASKS) * len(BLOCKS) * 2 for n in tested)
    repeated = {}
    if replay:
        for t in TASKS:
            d = str(tested[-1])
            key = (t, d, "middle", "b")
            folder = ROOT.joinpath("trials", *key)
            with TemporaryDirectory() as temp:
                result = execute(t, (folder / "generated.py").read_text(), Path(temp))
            assert (result["task_complete"], result["choice"]) == outcomes[key]
            repeated[t] = list(outcomes[key])
    followup = Counter()
    extra_threads = set()
    for path in sorted((ROOT / "packing-refinement/trials/packing").glob("*/*/*/score.json")):
        folder = path.parent
        d, b, p = folder.parts[-3:]
        score = load(path)
        thread, count = verify_turn(folder / "controller")
        assert thread == score["thread"] and thread not in threads | extra_threads
        extra_threads.add(thread)
        primary = ROOT / "trials/packing"
        order = load(primary / "8" / b / p / "manifest.json")["order"]
        relevant = f"packing-{p}"
        order.remove(relevant)
        n = int(d)
        prefix = order[:n]
        prefix.insert({"early": 0, "middle": n // 2, "late": n}[b], relevant)
        manifest = load(folder / "manifest.json")
        assert manifest["order"] == prefix
        ctx, frames, instruction = current("packing")
        ctx["earlier_visits"] = [
            dict(command=visits[k]["command"], first=i, last=i) for i, k in enumerate(prefix, 1)
        ]
        hashes = [visits[k]["image"] for k in prefix] + [sha(f) for f in frames]
        packet = load(folder / "controller/input.json")
        assert packet == dict(instruction=instruction, context=ctx, hashes=hashes)
        assert count == score["images"] == len(hashes)
        if n in (0, 8):
            assert packet == load(primary / d / b / p / "controller/input.json")
        assert (
            load(folder / "controller/reply.json")["program"] + "\n"
            == (folder / "generated.py").read_text()
        )
        assert manifest["goal"] == {profile: target("packing", profile) for profile in ("a", "b")}
        followup[d] += 1
    if final:
        assert followup == {str(i): 6 for i in (0, 1, 2, 4, 8)}
    visual_only = Counter()
    for path in sorted((ROOT / "camera-only/trials").glob("*/*/*/*/score.json")):
        folder = path.parent
        t, d, b, p = folder.parts[-4:]
        counterpart = ROOT.joinpath("trials", t, d, b, p)
        if not final and not (counterpart / "score.json").is_file():
            continue
        expected = load(counterpart / "controller/input.json")
        for v in expected["context"]["earlier_visits"]:
            del v["command"]
        assert load(folder / "controller/input.json") == expected
        assert load(folder / "manifest.json") == load(counterpart / "manifest.json")
        thread, count = verify_turn(folder / "controller")
        score = load(path)
        assert thread not in threads | extra_threads and score["thread"] == thread
        assert count == len(expected["hashes"]) == score["images"]
        extra_threads.add(thread)
        assert b == "middle" and d in ("0", "420")
        visual_only[d] += 1
    if final:
        assert visual_only == {"0": 10, "420": 10}
    assigned = schedule()
    assert assigned == load(RANDOM_RUN / "design.json")["assignments"]
    slots = {(r["task"], str(r["added"]), r["background_block"]): r for r in assigned}
    randomized = Counter()
    for path in sorted((RANDOM_RUN / "trials").glob("*/*/*/*/score.json")):
        folder = path.parent
        t, d, b, p = folder.parts[-4:]
        counterpart = ROOT.joinpath("trials", t, d, b, p)
        if not final and not (counterpart / "score.json").is_file():
            continue
        row = slots[t, d, b]
        slot = row["slot"]
        n = int(d)
        lo = 1 + (row["band"] - 1) * (n + 1) // 3
        hi = row["band"] * (n + 1) // 3
        assert lo <= slot <= hi
        old = load(counterpart / "manifest.json")
        relevant = f"{t}-{p}"
        old["order"].remove(relevant)
        old["order"].insert(slot - 1, relevant)
        ctx, frames, instruction = current(t)
        old["hashes"] = [visits[k]["image"] for k in old["order"]] + [sha(f) for f in frames]
        ctx["earlier_visits"] = [
            dict(command=visits[k]["command"], first=i, last=i)
            for i, k in enumerate(old["order"], 1)
        ]
        assert old == load(folder / "manifest.json")
        assert load(folder / "controller/input.json") == dict(
            context=ctx, hashes=old["hashes"], instruction=instruction
        )
        thread, count = verify_turn(folder / "controller")
        result = load(path)
        assert count == len(old["hashes"]) == result["images"] and result["thread"] == thread
        assert thread not in threads | extra_threads
        extra_threads.add(thread)
        reply = load(folder / "controller/reply.json")
        assert (folder / "generated.py").read_text() == reply["program"] + "\n"
        if result["physical"]["task_complete"]:
            assert (folder / "execution.mp4").stat().st_size > 500
        randomized[d] += 1
    if final:
        assert randomized == {str(n): 30 for n in LEVELS}
    audit = dict(
        unique_controller_threads=len(threads),
        additional_low_load_packing_trials=dict(followup),
        additional_unlabeled_camera_trials=dict(visual_only),
        additional_randomized_position_trials=dict(randomized),
        all_verified_distinct_controller_threads=len(threads | extra_threads),
        fresh_trials_by_condition=dict(samples),
        supplied_preference_motor_checks=10,
        base_visual_packets=len(visits),
        exact_distinct_household_sheets=len({x["image"] for x in visits.values() if "seed" in x}),
        independently_reexecuted_high_load_endpoints=repeated,
    )
    if final:
        used_sources = set(Path("tools").glob("replay_load*.py"))
        used_sources.add(Path(__file__).resolve().relative_to(Path.cwd()))
        used_sources.update(Path("tools").glob("bench_*.py"))
        used_sources.update(
            Path(p)
            for p in (
                "tools/four_decisions.py",
                "tools/packing_memory_trial.py",
                "tools/repeated_five.py",
                "tools/keepsake_study.py",
                "tools/ordering_curriculum.py",
                "visual_prefs/playback.py",
                "visual_prefs/study.py",
                "visual_prefs/interaction_astra.py",
                "visual_prefs/five_study.py",
                "visual_prefs/interaction_study.py",
            )
        )
        audit["source"] = dict(
            commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            mujoco=version("mujoco"),
            study_source_sha256={str(p): sha(p) for p in sorted(used_sources)},
        )
        save(ROOT / "audit.json", audit)
    print(audit, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    check(args.final, args.replay)
