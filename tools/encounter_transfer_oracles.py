"""Astra capability checks on each new desk and packing layout, isolated from learners."""

import random
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from tools import encounter_transfer as e
from tools import encounter_transfer_scenes as s
from tools.four_decisions import GUIDE
from tools.keepsake_rollouts import INSTRUCTION
from tools.packing_memory_trial import ask
from visual_prefs.interaction_study import snapshot


def check(family, layout, profile, *, by_description=False):
    folder = (
        e.ROOT
        / ("perception-control" if by_description else "explicit-control")
        / family
        / str(layout)
        / profile
    )
    if (folder / "score.json").exists():
        return
    for _ in range(900):
        if (e.ROOT / "capability" / family / str(layout) / "ready.json").exists():
            break
        time.sleep(1)
    e.controls(family, layout)
    cmd, images, apparatus, motor = s.opening(family, layout)
    target = s.target(family, layout, profile)
    i = int(target[-1])
    if family == "packing":
        order = s.PACK[layout][0]
        x = apparatus["pickup_x_mm"][order.index(i)]
        command = cmd + f" Put the mount currently at x={x} mm in the rigid sleeve."
        prompt = INSTRUCTION
    else:
        x = (130, -130)[i] * (-1 if layout % 2 else 1)
        command = cmd + f" Put the notebook currently at x={x} mm on the writing mat."
        if by_description:
            cue = "I just handled" if profile == "a" else "with the red bookmark"
            command = cmd + f" Use the notebook {cue}."
        prompt = GUIDE + " " + motor
    reply = ask(
        folder / "controller",
        prompt,
        dict(command=command, apparatus=apparatus, current_visit_images=len(images)),
        images,
    )
    code = reply.get("program")
    result = e.measure(folder, family, layout, code if isinstance(code, str) else "")
    snapshot(
        folder / "score.json",
        dict(
            family=family,
            layout=layout,
            profile=profile,
            target=target,
            choice=result["choice"],
            complete=result["task_complete"],
            match=bool(result["task_complete"] and result["choice"] == target),
        ),
    )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("--by-description", action="store_true")
    by_description = cli.parse_args().by_description
    snapshot(
        e.ROOT / "explicit-control/registration.json",
        dict(
            purpose="Independent feasibility diagnostic. Give Astra the desired source identity by coordinate. "
            "Use identical current images, motor API and scoring. No pilot scores are replaced or excluded.",
            layouts=dict(books=list(range(8)), packing=list(range(12))),
            profiles=["a", "b"],
        ),
    )
    tasks = list(product(["books"], range(8), "ab")) + list(product(["packing"], range(12), "ab"))
    if by_description:
        snapshot(
            e.ROOT / "perception-control/registration.json",
            dict(
                purpose="Can a fresh controller recognize the target notebook from the current images "
                "when explicitly told the criterion but never the target location?",
                family="books",
                layouts=list(range(8)),
                profiles=["a", "b"],
                analysis="Diagnostic after inspecting the book scene design and before asking these controllers.",
            ),
        )
        tasks = list(product(["books"], range(8), "ab"))
    random.Random("motor-only-controls").shuffle(tasks)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda t: check(*t, by_description=by_description), tasks))
