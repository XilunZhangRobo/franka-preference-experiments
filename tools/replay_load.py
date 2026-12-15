"""Evaluate direct visual replay on the same five physical decisions as history grows."""

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product

from tools.check_repeated_evidence import verify_turn
from tools.four_decisions import GUIDE, module
from tools.four_decisions import ROOT as BENCH
from tools.keepsake_study import sequence
from tools.ordering_curriculum import run_program
from tools.packing_memory_trial import INSTRUCTION, opening, scene
from tools.repeated_five import RepeatedExperiment
from tools.replay_load_visits import FAMILIES, ROOT, TASKS, household_order
from visual_prefs.interaction_study import load, sha, snapshot

LOADS = (0, 8, 32, 100, 200)
BLOCKS = ("early", "middle", "late")
FORMAT = " Each historical visit is shown as one four-panel camera sheet, read across each row. Current views follow all the visits."
ERRORS = (ValueError, TypeError, KeyError, SyntaxError, IndexError, ArithmeticError)


def registration():
    info = dict(
        tasks=list(TASKS),
        loads=list(LOADS),
        position_blocks=list(BLOCKS),
        profiles=["a", "b"],
        comparison="Fresh no-history decision per block is scored for both profiles. Fresh one-relevant-visit and loaded decisions per profile and block. One distinct decision per current task; same target bytes at all loads, same distractors between the two profiles.",
        distractors="Four representative cross-task visits plus seeded instances of seven independent household corrections. Distractors are actual actions by a simulated human. Each visit is four sampled frames in a 768 by 576 RGB image. No notes, labels, response descriptions or personal rules are supplied.",
        threshold="Among tasks with 5 or more one-visit matches out of 6, flag first tested load with a net drop of 2 or more matches and losses in at least two position blocks. Say sustained only if repeated at a higher load. A single estimate is exploratory.",
        diagnostics="Compare each loaded action with its matched empty and one-visit actions, counting cold defaults, adverse changes, rescues and incomplete executions separately. Input delivery or service failures never count as preference failures.",
        ordering="Nested history within each block. Early, middle, late reflect the position of the relevant visit. Four cross-task and seven seeded families. Shared personal preferences for unrelated decisions; the held-out preference differs between the paired people.",
        sample="Five transfer tasks, one fixed layout each, two simulated profiles. Three controlled order blocks and independent calls per task/profile/load. No retuning the needle, judge or instructions to produce degradation.",
        extension="200 added corrections is the planned upper stress point. Record actual request counts and input tokens. If the interface rejects a length deterministically, report delivery ceiling separately and skip requests that exceed that boundary; if necessary test intermediate lengths.",
        control="One additional distractor-only comparison with 100 visits per block and task, scored against both profiles.",
        command_suffix=FORMAT,
    )
    snapshot(ROOT / "design.json", info)


def background(task, block, extended=False):
    b = BLOCKS.index(block)
    # Keep the same four cross-task preference histories for both people.
    related = [f"{t}-a" for t in TASKS if t != task]
    rng = random.Random(15291 + b)
    rng.shuffle(related)
    common = household_order(b)
    # Different seeded household visits across blocks at low loads, with a balanced
    # sample of the activity types. Maintain exact nesting as the prefix increases.
    offset = 49 * b
    common = common[offset:] + common[:offset]
    for slot, label in zip((1, 3, 5, 7), related):
        common.insert(slot, label)
    if extended:
        for seed in range(361, 411):
            families = list(FAMILIES)
            rng.shuffle(families)
            common.extend(f"{f}-{seed}" for f in families)
    seen = set()
    unique = []
    for key in common:
        digest = load(ROOT / "visits" / key / "visit.json")["image"]
        if digest not in seen:
            seen.add(digest)
            unique.append(key)
    return unique


def history(task, p, block, dose, position=None):
    if dose == "cold":
        return []
    alone = dose == "background"
    n = 100 if alone else int(dose)
    keys = background(task, block, extended=n > max(LOADS))[:n] if n else []
    assert len(keys) == n
    if not alone:
        pos = {"early": 0, "middle": n // 2, "late": n}[block] if position is None else position
        if not 0 <= pos <= n:
            raise ValueError(f"Invalid relevant-visit position {pos} for {n} other visits")
        keys.insert(pos, f"{task}-{p}")
    assert len(keys) == len(set(keys))
    return keys


def current(task):
    if task == "packing":
        ctx, imgs = opening("west")
        return ctx, imgs, INSTRUCTION + FORMAT
    command, imgs, apparatus, motor = module(task).probe("contrast", BENCH / task)
    return (
        dict(command=command, apparatus=apparatus, current_visit_images=len(imgs)),
        imgs,
        GUIDE + " " + motor + FORMAT,
    )


def target(task, p):
    if task == "packing":
        return {"a": "item0", "b": "item1"}[p]
    return module(task).target("contrast", p)


def execute(task, code, dest):
    if task != "packing":
        return module(task).run("contrast", code, dest)
    sim = scene("west", sleeve_contacts=True)
    try:
        sim.record(dest)
        status, _ = run_program(sim, code)
        metrics = sim.metrics()
        return dict(
            task_complete=metrics["task_complete"],
            choice=metrics["protected"],
            execution=status,
            supported=metrics["supported"],
        )
    finally:
        sim.close()


def trial(job, output=None, historical_commands=True, position=None):
    task, p, block, dose = job
    dest = (ROOT / "trials" if output is None else output) / task / dose / block / p
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "score.json").exists():
        return
    keys = history(task, p, block, dose, position)
    folders = [ROOT / "visits" / k for k in keys]
    hist, bounds = sequence(
        [(load(d / "visit.json")["command"], [d / "visit.jpg"]) for d in folders]
    )
    ctx, here, prompt = current(task)
    if bounds:
        if not historical_commands:
            for visit in bounds:
                del visit["command"]
        ctx["earlier_visits"] = bounds
    images = hist + here
    hashes = [sha(f) for f in images]
    assert len(set(hashes[: len(hist)])) == len(hist)
    snapshot(
        dest / "manifest.json",
        dict(order=keys, hashes=hashes, goal={p0: target(task, p0) for p0 in ("a", "b")}),
    )
    turn = dest / "controller"
    reply = RepeatedExperiment(ROOT, 1).ask(turn, prompt, ctx, images)
    thread, num = verify_turn(turn)
    assert num == len(images) and load(turn / "input.json")["hashes"] == hashes
    try:
        code = reply["program"]
        if not isinstance(code, str):
            raise TypeError("Program was not text")
        (dest / "generated.py").write_text(code + "\n")
        result = execute(task, code, dest)
    except ERRORS as exc:
        result = dict(task_complete=False, choice=None, error=repr(exc))
    used = []
    for f in turn.glob("session/*/attempt-*/events.jsonl"):
        lines = [json.loads(s) for s in f.read_text().splitlines()]
        if any(e.get("thread_id") == thread for e in lines):
            used.extend(
                e["usage"]["input_tokens"]
                for e in lines
                if e["type"] == "turn.completed" and "usage" in e
            )
    snapshot(
        dest / "score.json",
        dict(
            physical=result,
            thread=thread,
            images=num,
            tokens=used[-1] if used else None,
            task=task,
            profile=p,
            block=block,
            dose=dose,
        ),
    )
    print(task, p, block, dose, result["choice"], flush=True)


def jobs(dose):
    ps = ("shared",) if dose in ("cold", "background") else ("a", "b")
    rows = list(product(TASKS, ps, BLOCKS, (dose,)))
    random.Random("replay-load-v1-" + dose).shuffle(rows)
    return rows


def input_failure(folder):
    """Distinguish a rejected visual request from a model's decision or a transient service failure."""
    patterns = (
        r"context.{0,50}(exceed|too long|maximum|too large)",
        r"(exceed|maximum|too many|limit).{0,45}(image|context|input token)",
        r"(image|token).{0,45}(limit of|exceed|maximum)",
        r"request entity too large|payload too large|413 request",
    )
    for f in sorted((folder / "controller/session").glob("*/attempt-*/*")):
        if f.name not in ("events.jsonl", "error.json", "stderr.txt"):
            continue
        for line in f.read_text(errors="replace").splitlines():
            if any(re.search(p, line, re.I) for p in patterns):
                return {"file": str(f), "excerpt": line[:1200]}
    return None


def capacity_probe(dose):
    # Use actual, preassigned study cells. Do not ask a separate easier question
    # to establish whether the original task packet fits.
    for task in ("packing", "material"):
        job = (task, "b", "middle", dose)
        try:
            trial(job)
        except Exception:
            dest = ROOT / "trials" / task / dose / "middle" / "b"
            failure = input_failure(dest)
            if failure:
                snapshot(dest / "input-rejected.json", failure)
                continue
            raise
        return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "doses",
        nargs="+",
        choices=[
            "cold",
            "background",
            *map(str, LOADS),
            "extension",
            "packing-refinement",
            "camera-only",
        ],
    )
    opts = parser.parse_args()
    registration()
    for dose in opts.doses:
        if dose == "camera-only":
            detail = ROOT / "camera-only"
            snapshot(
                detail / "design.json",
                dict(
                    reason="The original replay runner supplies historical task requests with visit boundaries. These can help locate the relevant image without inspecting every image.",
                    comparison="Remove only the historical command fields. Retain the exact images, numeric visit boundaries, current command, motor instructions, simulator and target. One fresh draw per profile and task at +0 and +420, relevant visit in the middle.",
                    tasks=list(TASKS),
                    profiles=["a", "b"],
                    loads=[0, 420],
                    block="middle",
                ),
            )
            schedule = [(t, p, "middle", d) for t, p, d in product(TASKS, ("a", "b"), ("0", "420"))]
            random.Random(47211).shuffle(schedule)
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(trial, j, detail / "trials", False) for j in schedule]
                for future in as_completed(futures):
                    future.result()
            continue
        if dose == "packing-refinement":
            detail = ROOT / "packing-refinement"
            snapshot(
                detail / "design.json",
                dict(
                    reason="Packing dropped from 6/6 to 3/6 at +8 and returned to 5/6 at +32. Follow up this interim observation with fresh draws.",
                    loads=[0, 1, 2, 4, 8],
                    profiles=["a", "b"],
                    blocks=list(BLOCKS),
                    comparison="Repeat the original +0 and +8 inputs and test their background prefixes at +1, +2 and +4. Retain exactly the same current scene, visual demonstration and physical scoring rule. This is a selected follow-up, independent from the primary estimates.",
                ),
            )
            schedule = [
                (t, p, b, d)
                for d in ("0", "1", "2", "4", "8")
                for t, p, b, _ in jobs(d)
                if t == "packing"
            ]
            random.Random(22511).shuffle(schedule)
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(trial, j, detail / "trials") for j in schedule]
                for future in as_completed(futures):
                    future.result()
            continue
        if dose == "extension":
            snapshot(
                ROOT / "extension-design.json",
                dict(
                    reason="200 delivered 126637 input tokens on the packing probe. Add a level near the configured default context window using the same profiles, task scenes and history prefixes.",
                    levels=[420, 320],
                    rule="Try 420. If both upper packets are rejected for size, use 320 instead. This supplementary decision is driven by delivery, not scores.",
                ),
            )
            if not (ROOT / "extended-bank.json").exists():
                raise ValueError("Build the extended visit bank first")
            dose = next((n for n in ("420", "320") if capacity_probe(n)), None)
            if dose is None:
                print("Both supplementary lengths rejected by the interface", flush=True)
                continue
        if dose in ("100", "200") and not capacity_probe(dose):
            print("Verified input rejection for both probe tasks at", dose, flush=True)
            continue
        errors = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {pool.submit(trial, j): j for j in jobs(dose)}
            for fut in as_completed(futures):
                try:
                    fut.result()
                except Exception as exc:
                    j = futures[fut]
                    errors.append((j, str(exc)))
                    print("Unscored", j, str(exc)[:240], flush=True)
        if errors:
            print("Unavailable cells", len(errors), "at", dose, flush=True)


if __name__ == "__main__":
    main()
