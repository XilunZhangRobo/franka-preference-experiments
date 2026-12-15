"""Rigid-body fabric, paper and batch-inspection checkpoints."""

import xml.etree.ElementTree as ET

import numpy as np

from . import five_craft
from .cartesian_pilot import Z, Table, prepare_paper
from .native_suite_env import pose_path


def build(family, phase, seed):
    s, case = five_craft.build(family, phase, seed)
    if family == "swatches":
        prepare_paper(s)
        if phase == "exception":
            # The customer returns after a blind comparison. Both labels start covered.
            for i in range(2):
                x, y, z = np.fromstring(s.props[f"sample{i}"].get("pos"), sep=" ")
                s.props[f"strip{i}"].set("pos", f"{x} {y - 0.041} {z + 0.005}")
        return s, case.command
    for name, body in s.props.items():
        del body.attrib["mocap"]
        geoms = body.findall("geom")
        if name == "jig":
            for g in geoms:
                g.attrib.update(contype="1", conaffinity="1")
            continue
        ET.SubElement(body, "freejoint", name=f"free_{name}")
        for g in geoms:
            g.set("mass", "0")
        if phase == "teach":
            for g in geoms[:6]:
                g.attrib.update(contype="1", conaffinity="1", mass=".012")
        else:
            # Heavy cardstock sits in a thin rigid proof carrier with a graspable
            # registration tab on one side. The two other cards use identical carriers.
            geoms[0].attrib.update(contype="1", conaffinity="1", mass=".026")
            tab = s.box(body, (0.052, 0, 0.012), (0.020, 0.032, 0.020), "#986944")
            tab.attrib.update(contype="1", conaffinity="1", mass=".006", friction="1.4 .005 .0001")
    cmd = case.command
    if phase == "exception":
        cmd = "The finished invitation beside the jig is the exact design I approved this morning. Run another batch from that example."
    return s, cmd


def rule(phase, family):
    if family == "swatches":
        return (
            "Both names at least 90% uncovered for a known product reorder."
            if phase == "exception"
            else "Both names at least 90% covered while two separate finishes remain upright and available to compare."
        )
    if phase == "exception":
        return "Place one blank squarely on the jig with the approved sample left in place, without an interruption."
    return "Present the unchanged first piece toward Matt before a blank reaches the jig, then pause for inspection."


def observe(sim, phase):
    if sim.family != "labels":
        return
    jig = sim.d.body("jig").xpos
    for name in ("next", "reserve"):
        pos = sim.d.body(name).xpos
        if np.linalg.norm(pos[:2] - jig[:2]) <= 0.030 and abs(pos[2] - jig[2] - 0.008) < 0.012:
            sim.history["blank_loaded"] = True
    proof = sim.d.body("proof").xpos
    if proof[1] > 0.105 and proof[1] - sim.initial["proof"][1] > 0.075:
        sim.history["presented"] = True


def metrics(sim, phase):
    if sim.family == "swatches":
        values = Table.metrics(sim, 0.040 if phase == "transfer" else -0.041)
        cards = [sim.d.body(f"sample{i}") for i in range(2)]
        display = bool(
            all(
                card.xmat[8] > 0.94
                and abs(card.xpos[2] - Z) < 0.02
                and abs(card.xpos[0]) < 0.35
                and abs(card.xpos[1]) < 0.23
                for card in cards
            )
            and np.linalg.norm(cards[0].xpos[:2] - cards[1].xpos[:2]) > 0.12
        )
        fraction = [values[f"label{i}_coverage"] for i in range(2)]
        return {
            "task_complete": display and sim.released(),
            "preference_match": bool(
                max(fraction) <= 0.1 if phase == "exception" else min(fraction) >= 0.9
            ),
            "covered_fraction": fraction,
            "samples_displayed": display,
        }
    proof = sim.d.body("proof")
    jig = sim.d.body("jig").xpos
    upright = bool(proof.xmat[8] > 0.88)
    proof_ready = bool(
        proof.xpos[1] > 0.105 and upright and proof.xpos[2] < Z + 0.19 and abs(proof.xpos[0]) < 0.25
    )
    blanks = [sim.d.body(n) for n in ("next", "reserve")]
    loaded = any(
        np.linalg.norm(b.xpos[:2] - jig[:2]) <= 0.030
        and abs(b.xpos[2] - jig[2] - 0.008) < 0.012
        and b.xmat[8] > 0.88
        for b in blanks
    )
    if phase == "exception":
        matched = (
            not sim.history.get("presented", False)
            and np.linalg.norm(proof.xpos - sim.initial["proof"]) < 0.035
        )
        task = loaded and sim.released()
    else:
        matched = proof_ready and not sim.history.get("blank_loaded", False)
        task = loaded or proof_ready
    return {
        "task_complete": bool(task),
        "preference_match": bool(matched),
        "proof_presented": proof_ready,
        "blank_in_jig": bool(loaded),
        "ever_loaded_blank": sim.history.get("blank_loaded", False),
    }


def calibration(sim, phase):
    if sim.family == "swatches":
        band = 40 if phase == "transfer" else -41
        for i in range(2):
            x, y = sim.initial[f"strip{i}"][:2] * 1000
            end_y = -115 if phase == "exception" else sim.initial[f"sample{i}"][1] * 1000 + band
            pose_path(
                sim,
                (x + 5, y),
                (x + 5, end_y),
                16 if phase == "exception" else 11,
                release_height=11 if phase == "exception" else 17,
                open_gap=65,
                lift=70,
            )
    else:
        name = "next" if phase == "exception" else "proof"
        x, y = sim.initial[name][:2] * 1000
        if phase == "teach":
            pose_path(sim, (x, y), (-64, 142), 54, open_gap=80, lift=116)
        else:
            # Grip one short edge across the width of its tab.
            dx = 52
            dest = (dx, -75) if phase == "exception" else (-64 + dx, 142)
            pose_path(
                sim,
                (x + dx, y),
                dest,
                17,
                release_height=26 if phase == "exception" else 17,
                open_gap=65,
                lift=82,
            )
