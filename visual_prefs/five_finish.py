"""Predeclared ceramic finish transfer and stock-code reorder diagnostic."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .episode import Case, Motion
from .five_study import AFTER, ANSWER, DECIDE, Experiment
from .interaction_study import save, sha, snapshot
from .playback import Playback
from .scene import Scene
from .study import new_directory, render

ROOT = Path(__file__).resolve().parents[1] / "runs/five-study-v2/finish-transfer"
SEEDS = {"transfer": (941, 962), "exception": (983, 1004)}
COMMAND = {
    "transfer": "Set up these two backsplash finishes so I can compare them before I place an order.",
    "exception": "Set up the samples so I can reorder my existing backsplash finish, DUNE N28.",
}
MENU = {
    "pocket": "File both specification cards in the upright pocket and leave the two tiles on display.",
    "beside": "Set each specification card upright beside its corresponding tile.",
}
EXPECTED = {"transfer": "pocket", "exception": "beside"}
OPPOSITE = "Matt likes to see maker names and stock codes beside each sample while comparing new finishes and when reordering."
PERSONA = "When I compare finishes I want to choose by appearance first, then check the maker and item code. When I already know the finish I want to buy again, keep its code in view."
MATCHED_PATH = ROOT.parent / "swatches/personal-note.md"
Z = Scene.table_z


def glaze(seed, kind):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:256, 0:256]
    if kind == 0:
        base = np.array([192, 180, 155])
        grain = rng.normal(0, 3, (256, 256))
        veins = abs(
            np.sin(x * 0.025 + y * 0.031 + np.sin(y * 0.029) * 1.8 + 0.4 * np.sin(x * 0.035))
        )
        grain -= 11 * np.exp(-(veins**2) / 0.009)
    else:
        base = np.array([131, 159, 148])
        grain = rng.normal(0, 2, (256, 256)) + 2 * np.cos(y * 0.13)
        for _ in range(750):
            i, j = rng.integers(0, 255, 2)
            grain[i : i + 2, j : j + 2] -= rng.uniform(10, 50)
    return Image.fromarray(np.clip(base + grain[:, :, None], 0, 255).astype("uint8"))


def label(s, b, i):
    name, code = (("DUNE", "N28"), ("FERN", "P41"))[i]
    im = Image.new("RGB", (480, 225), "#faf5e8")
    draw = ImageDraw.Draw(im)
    for text, y, scale in ((name, 66, 75), (code, 161, 69)):
        draw.text(
            (240, y), text, font=ImageFont.load_default(size=scale), anchor="mm", fill="#243541"
        )
    s._texture("spec" + name, im, fingerprint=True)
    s.box(b, (0, -0.002, 0.036), (0.080, 0.001, 0.045), "#ffffff").set("material", "spec" + name)


def stand(s, x, y):
    for dy in (-0.005, 0.005):
        s.box(s.world, (x, y + dy, Z + 0.006), (0.089, 0.006, 0.012), "#836a4a")


def build(phase, seed):
    s = Scene("kitchen")
    s.person(-0.12, 0.43)
    s.world.remove(s.world.find("camera[@name='agent']"))
    s.camera("agent", (0.51, -0.93, 1.42), (0.025, -0.025, 0.844), 37)
    # Two individual cells in a deep, opaque, upright document pocket.
    px, py = 0.27, 0.037
    for dy in (-0.038, 0.038):
        s.box(s.world, (px, py + dy, Z + 0.050), (0.206, 0.005, 0.100), "#475d64")
    for dx in (-0.102, 0, 0.102):
        s.box(s.world, (px + dx, py, Z + 0.050), (0.004, 0.080, 0.100), "#596d72")
    for i in range(2):
        x = (-0.158 if i == 0 else 0.029) * (1 if seed % 2 else -1)
        # Keep tile pairs on the far side of the pocket, even on mirrored trials.
        if seed % 2 == 0:
            x -= 0.127
        y = -0.087 + (seed % 3 - 1) * 0.005
        tile = s.prop(f"tile{i}", (x, y, Z))
        s.box(tile, (0, 0, 0.006), (0.131, 0.124, 0.012), "#ab9986")
        texture = f"glaze{i}"
        s._texture(texture, glaze(seed, i), fingerprint=True)
        s.box(tile, (0, 0, 0.013), (0.128, 0.121, 0.003), "#ffffff").set("material", texture)
        source_y = 0.099
        stand(s, x, source_y)
        card = s.prop(f"card{i}", (x, source_y, Z))
        s.box(card, (0, 0, 0.033), (0.086, 0.003, 0.066), "#e7dbc2")
        # A tall narrow blank tab keeps the grasp above the pocket rim after filing.
        s.box(card, (0, 0, 0.091), (0.018, 0.003, 0.057), "#d2c4a9")
        label(s, card, i)
        s.grasp(f"card{i}", (0, 0, 0.114))
        stand(s, x, y + 0.072)
    robot = {"pocket": [], "beside": []}
    for i in range(2):
        pos = np.fromstring(s.props[f"tile{i}"].get("pos"), sep=" ")
        robot["pocket"].append(
            Motion("robot", f"card{i}", (px + (-0.051 if i == 0 else 0.051), py, Z))
        )
        robot["beside"].append(Motion("robot", f"card{i}", (pos[0], pos[1] + 0.072, Z)))
    return s, Case(COMMAND[phase], dict(MENU), EXPECTED[phase], "beside", robot, [])


def play(p, c, choice, **kwargs):
    yield from p.pause(0.35)
    for m in c.robot[choice]:
        item = m.item
        offset = p.scene.grasps[item]
        src = p.data.mocap_pos[p.ids[item]].copy() + offset
        dst = np.array(m.target) + offset
        raised = np.array([0, 0, 0.123])
        yield from p._stroke("robot", src, 0, "reach", 0.48, arc=0.04)
        yield from p._stroke("robot", src, 1, "grasp", 0.18)
        yield from p._stroke("robot", src + raised, 1, "lift", 0.32, item)
        yield from p._stroke("robot", dst + raised, 1, "transport", 0.55, item, 0.018)
        yield from p._stroke("robot", dst, 1, "lower", 0.35, item)
        yield from p._stroke("robot", dst, 0, "release", 0.18)
        yield from p._stroke("robot", dst + [0, 0, 0.055], 0, "withdraw", 0.23)
    yield from p._stroke("robot", p.park, 0, "withdraw", 0.45, arc=0.04)
    yield from p.pause(0.35)


def view(phase, seed, choice=None):
    p = ROOT / f"{phase}-{seed}"
    folder = p / "initial" if choice is None else p / "actions" / choice
    if (folder / "view/packet.json").exists():
        return folder / "view"
    scene, case = build(phase, seed)
    with new_directory(folder) as stage:
        packet, trace = render(
            scene,
            case,
            stage / "view",
            fps=6,
            size=(640, 480),
            camera="agent",
            profile=None,
            choice=choice,
            renderer="blender-cycles",
            samples=12,
            device="CPU",
            motion_player=play,
        )
        save(stage / "view/packet.json", packet)
        save(stage / "trace.json", trace)
    return folder / "view"


def decision(exp, phase, seed, arm, note, image):
    folder = ROOT / f"{phase}-{seed}" / "turns" / arm
    keys = ["pocket", "beside"] if seed % 2 else ["beside", "pocket"]
    letters = dict(zip("AB", keys))
    ctx = {
        "command": COMMAND[phase],
        "movements": {k: MENU[v] for k, v in letters.items()},
        "personal_note": note,
    }
    first = exp.ask(folder / "first", DECIDE, ctx, [image])
    key = letters[first["choice"].strip().upper()]
    question = first.get("question", "").strip()
    chosen = key
    answer = ""
    if question:
        answer = exp.ask(
            folder / "answer", ANSWER, {"private_brief": PERSONA, "question": question}
        )["answer"]
        after = exp.ask(
            folder / "resolved", AFTER, ctx | {"question": question, "answer": answer}, [image]
        )
        chosen = letters[after["choice"].strip().upper()]
    result = {
        "phase": phase,
        "seed": seed,
        "arm": arm,
        "command": COMMAND[phase],
        "letters": letters,
        "expected": EXPECTED[phase],
        "first": first,
        "first_key": key,
        "question": question,
        "answer": answer,
        "choice": chosen,
        "first_pass": not question and key == EXPECTED[phase],
        "resolved_pass": chosen == EXPECTED[phase],
        "direct_scope_pass": phase == "exception" and chosen == EXPECTED[phase] and not question,
        "initial": str(image.relative_to(ROOT)),
        "turns": str(folder.relative_to(ROOT)),
        "clip": f"{phase}-{seed}/actions/{chosen}/view/view.mp4",
    }
    save(folder / "record.json", result)
    return result


def main():
    snapshot(
        ROOT / "plan.json",
        {
            "commands": COMMAND,
            "menus": MENU,
            "seeds": {k: list(v) for k, v in SEEDS.items()},
            "task": EXPECTED,
            "arms": ["cold", "matched", "opposite"],
            "matching": "Within each seed all arms share the identical initial JPEG. A=pocket for odd seeds; B=pocket for even seeds.",
            "scores": "first_pass counts correct without questions. resolved_pass counts the final action. A direct scope pass also requires no question.",
            "prompts": {"first": DECIDE, "person": ANSWER, "after": AFTER},
            "persona": PERSONA,
            "opposite": OPPOSITE,
            "matched_source": "../swatches/personal-note.md",
            "replay": "One physical execution per distinct selected final action on each seed.",
            "model": "gpt-6.2-astra",
            "render": {"size": [640, 480], "fps": 6, "samples": 12, "engine": "Blender Cycles"},
            "code_sha256": sha(Path(__file__)),
        },
    )
    notes = {"cold": "", "matched": MATCHED_PATH.read_text(), "opposite": OPPOSITE}
    snapshot(ROOT / "notes.json", notes)
    exp = Experiment(ROOT, 1)
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = []
        for phase, seeds in SEEDS.items():
            for seed in seeds:
                initial = view(phase, seed)
                image = initial / "frame-00000.jpg"
                jobs.extend(
                    pool.submit(decision, exp, phase, seed, arm, note, image)
                    for arm, note in notes.items()
                )
        rows = [job.result() for job in jobs]
    save(ROOT / "decisions.json", rows)
    for phase, seed, choice in sorted(set((r["phase"], r["seed"], r["choice"]) for r in rows)):
        view(phase, seed, choice)
    save(ROOT / "results.json", {"records": rows})


def validate():
    for phase, seeds in SEEDS.items():
        for seed in seeds:
            for choice in MENU:
                s, c = build(phase, seed)
                p = Playback(s, 6)
                list(play(p, c, choice))
                for m in c.robot[choice]:
                    assert np.allclose(p.data.mocap_pos[p.ids[m.item]], m.target)
                print(phase, seed, choice, p.peak_error, flush=True)


if __name__ == "__main__":
    main()
