"""Face-out shelving, with a private collection and a shared returns shelf."""

from dataclasses import replace
from random import Random

from PIL import Image, ImageDraw, ImageFont

from .episode import Case, Motion
from .scene import Scene

LEFT = (-0.224, 0.055, 0.772)
RIGHT = (0.224, 0.055, 0.772)
ALBUMS = ("Daybreak", "Night Train")


def _title(scene, body, xyz, title, width):
    image = Image.new("RGB", (400, 126), "#f4e8c9")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=94)
    while draw.textlength(title, font=font) > 385:
        font = ImageFont.load_default(size=font.size - 2)
    draw.text((200, 63), title, font=font, anchor="mm", fill="#142325")
    material = f"cover_{len(scene.files)}"
    scene._texture(material, image)
    scene.box(body, xyz, (width, 0.001, 0.036), "#ffffff").set("material", material)


def _shelf(scene, records, shared):
    box = scene.box
    wood = "#885d46" if records else "#b78a5d"
    box(scene.world, (0, 0.075, 0.761), (0.62, 0.155, 0.022), wood)
    box(scene.world, (0, 0.147, 0.829), (0.62, 0.012, 0.135), wood)
    for side in (-1, 1):
        box(scene.world, (side * 0.302, 0.075, 0.814), (0.016, 0.155, 0.106), wood)
    if shared:
        box(scene.world, (0, 0.148, 0.977), (0.372, 0.019, 0.079), "#44564e")
        scene.label(scene.world, (0, 0.136, 0.978), "SHARED RETURNS\nA-Z BY TITLE", 0.358, 0.071)


def _volume(scene, key, title, color, origin, *, record=False, tab=None, pattern=0):
    body = scene.prop(key, origin)
    width, height = (0.123, 0.124) if record else (0.088, 0.126)
    depth = 0.016 if record else 0.031
    if not record:
        scene.box(body, (0, 0, height / 2), (width - 0.004, depth, height - 0.003), "#ddcfb1")
    for side in (-1, 1):
        scene.box(body, (0, side * depth / 2, height / 2), (width, 0.002, height), color)
    scene.box(body, (-width / 2, 0, height / 2), (0.004, depth, height), color)
    face = -depth / 2 - 0.002
    if record:
        for i in range(3):
            x = (i - 1) * width / 4
            h = (0.019, 0.041, 0.063)[(i + pattern) % 3]
            scene.box(body, (x, face, 0.01 + h / 2), (0.024, 0.001, h), "#e5b86f")
    else:
        for z in (0.015, 0.019, 0.106):
            scene.box(body, (0, face, z), (width * 0.81, 0.001, 0.0015), "#e4c78d")
    _title(scene, body, (0, face - 0.001, 0.084), title, width * 0.96)
    if tab:
        scene.box(body, (0.014, -0.002, height + 0.004), (0.015, 0.002, 0.024), tab)
    scene.grasp(key, (0, 0, height - 0.007))


def build(family, phase, seed):
    if family != "books" or phase not in {"teach", "transfer", "exception"}:
        raise ValueError((family, phase))
    records = phase == "transfer"
    shared = phase == "exception"
    scene = Scene("shared" if shared else "studio")
    scene.person(-0.11, 0.51)
    scene.world.remove(scene.world.find("camera[@name='agent']"))
    scene.camera("agent", (0.47, -0.81, 1.28), (0, 0.045, 0.910), 34)
    _shelf(scene, records, shared)
    rng = Random(f"shelf/{seed}")
    tones = ["#345c64", "#934a38", "#566047", "#6c526a"]
    rng.shuffle(tones)
    command = "Please put my records away." if records else "Please put my book away."
    if shared:
        command = "Please put this book on the shared returns shelf."
    if records:
        _volume(
            scene,
            "day",
            ALBUMS[0],
            tones[0],
            ((-1 if seed % 2 else 1) * 0.17, -0.19, 0.75),
            record=True,
        )
        _volume(
            scene,
            "night",
            ALBUMS[1],
            tones[1],
            ((1 if seed % 2 else -1) * 0.16, -0.19, 0.75),
            record=True,
            pattern=1,
        )
        _volume(scene, "resident", "Blue Sky", tones[2], (0, 0.06, LEFT[2]), record=True, pattern=2)
        options = {
            "left": "Shelve Daybreak at the left and Night Train at the right.",
            "right": "Shelve Night Train at the left and Daybreak at the right.",
            "ask": "Ask Matt a question.",
        }
        robot = {
            key: [Motion("robot", "day", a), Motion("robot", "night", b)]
            for key, a, b in (("left", LEFT, RIGHT), ("right", RIGHT, LEFT))
        }
        robot["ask"] = []
        scene.album_choice = rng.choice(("left", "right"))
        return scene, Case(command, options, "ask", "left", robot, [])
    for i, title in enumerate(("Atlas", "Map Room")):
        _volume(
            scene,
            f"resident{i}",
            title,
            tones[i],
            (-0.075 + i * 0.15, 0.06, LEFT[2]),
            tab=("#efaa49", "#86bbc4")[i] if not shared else None,
        )
    _volume(scene, "return", "Tide Pool", tones[2], (rng.uniform(-0.08, 0.10), -0.19, 0.75))
    options = {"left": "Place Tide Pool before Atlas.", "right": "Place Tide Pool after Map Room."}
    robot = {
        key: [Motion("robot", "return", target)]
        for key, target in (("left", LEFT), ("right", RIGHT))
    }
    expected = "right" if shared else "left"
    return scene, Case(
        command,
        options,
        expected,
        "right",
        robot,
        [Motion("human", "return", RIGHT if shared else LEFT)],
    )


def feedback(family, scene, case, choice):
    return list(case.human) if choice != case.expected else []


def answered(scene, case, question):
    """Call only after scoring the actual question as sufficient to elicit membership."""
    key = scene.album_choice
    title = "Daybreak" if key == "left" else "Night Train"
    scene.sound("day", question)
    scene.sound("night", f"Yes, please put {title} first. That's the one I play most.")
    exchange = [Motion("robot", "day", LEFT, "say"), Motion("human", "night", RIGHT, "say")]
    return replace(case, robot={**case.robot, "ask": exchange + case.robot[key]})
