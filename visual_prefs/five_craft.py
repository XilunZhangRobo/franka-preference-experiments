"""Sample comparisons and first-piece inspection at a small craft bench."""

from math import cos, pi, sin
from random import Random

from PIL import Image, ImageDraw, ImageFont

from .episode import Case, Motion
from .scene import Scene


def _print(scene, body, xyz, size, title, subtitle, ink, paper):
    image = Image.new("RGB", (640, 230), paper)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((8, 9, 631, 221), radius=18, outline=ink, width=6)
    draw.text((320, 81), title, font=ImageFont.load_default(size=81),
              anchor="mm", fill=ink)
    draw.text((320, 169), subtitle, font=ImageFont.load_default(size=48),
              anchor="mm", fill=ink)
    material = f"craft_print_{len(scene.files)}"
    scene._texture(material, image, fingerprint=True)
    scene.box(body, xyz, (*size, .0006), "#ffffff").set("material", material)


def _at(scene, item):
    return tuple(map(float, scene.props[item].get("pos").split()))


def _swatches(s, phase, seed):
    paper = phase == "transfer"
    rng = Random(seed)
    sign = 1 if seed % 2 else -1
    shift = rng.uniform(-.009, .009)
    z = s.table_z
    options = {"mask": "Place the plain strips over the printed bands.",
               "expose": "Place the plain strips alongside the printed bands."}
    actions = {key: [] for key in options}
    correction = []
    for i, (brand, code, color, light) in enumerate((
        ("KITE", "K-27", "#467a75", "#73a095"),
        ("ORIEL", "O-46", "#a15642", "#c68669"),
    )):
        x = shift + (.090 if i else -.090) * sign
        y = .044
        band = y + (.040 if paper else -.041)
        card = s.prop(f"sample{i}", (x, y, z))
        s.box(card, (0, 0, .002), (.145, .128, .004), "#d7c7a8")
        face_y = -.016 if paper else .016
        s.box(card, (0, face_y, .0049), (.134, .081, .0018), color)
        if paper:
            for k in range(8):
                s.rod(card, (-.061 + k*.015, face_y-.035, .0059),
                      (-.051 + k*.015, face_y+.035, .0059), .00055, light)
        else:
            for k in range(31):
                xx = -.063 + k * .0042
                s.rod(card, (xx, face_y-.038, .006), (xx, face_y+.038, .006), .00058, light)
            for k in range(15):
                yy = face_y-.035+k*.005
                s.rod(card, (-.065, yy, .0063), (.065, yy, .0063), .00048, color)
        _print(s, card, (0, band-y, .0045), (.123, .032), brand, code, "#243c39", "#eee7d3")
        name = f"strip{i}"
        strip = s.prop(name, (x, -.115, z))
        s.box(strip, (0, 0, .0025), (.132, .038, .005), "#b5ab93")
        s.box(strip, (0, 0, .0054), (.129, .035, .0008), "#e9dfc8")
        # A folded linen pull at the end allows the strip to be picked up.
        s.box(strip, (.055, 0, .010), (.012, .019, .011), "#986944")
        s.grasp(name, (.055, 0, .011))
        mask = (x, band, z+.005)
        aside = (x, y-.096, z)
        actions["mask"].append(Motion("robot", name, mask))
        actions["expose"].append(Motion("robot", name, aside))
        correction.append(Motion("human" if x < 0 else "human-left", name, mask))
    chosen = _at(s, "sample0")
    side = "human" if chosen[0] < 0 else "human-left"
    correction.extend([Motion(side, "sample0", (chosen[0], y, z+.031), "point"),
                       Motion(side, "strip0", actions["expose"][0].target)])
    command = {
        "teach": "Set out the chair fabrics so I can choose one for the order.",
        "transfer": "Set out the cover papers so I can choose a finish for the order.",
        "exception": "Set out the chair fabric cards so I can reorder the same SKU, K-27.",
    }[phase]
    expected = "expose" if phase == "exception" else "mask"
    return Case(command, options, expected, "expose", actions, correction if phase == "teach" else [])


def _jar(s, body, printed):
    for height, radius, thickness, color in (
        (.003, .037, .006, "#654534"), (.031, .040, .054, "#ad7043"),
        (.059, .037, .007, "#b98553"), (.064, .034, .006, "#765337"),
        (.070, .039, .009, "#b59a62"), (.075, .037, .002, "#d4bc88"),
    ):
        s.cyl(body, (0, 0, height), radius, thickness, color)
    for k in range(32):
        a = k*2*pi/32
        s.rod(body, (.039*cos(a), .039*sin(a), .067),
              (.039*cos(a), .039*sin(a), .073), .00065, "#907849")
    if printed:
        s.cyl(body, (0, 0, .0765), .030, .001, "#f5e7ca")
        _print(s, body, (0, 0, .0773), (.048, .028), "FIG", "PRESERVES", "#653e3c", "#f5e7ca")


def _invitation(s, body, printed):
    s.box(body, (0, 0, .002), (.123, .081, .004), "#cda98b")
    s.box(body, (0, 0, .0043), (.120, .079, .0006), "#f4e7d3")
    for dx in (-.052, .052):
        s.rod(body, (dx, -.031, .0048), (dx, .031, .0048), .0008, "#b1855f")
    if printed:
        _print(s, body, (0, 0, .0052), (.090, .051), "JUNE", "GARDEN PARTY", "#874e52", "#f4e7d3")


def _labels(s, phase, seed):
    jars = phase == "teach"
    sign = 1 if seed % 2 else -1
    z = s.table_z
    # The first piece has come off the press. The next blank waits at its side.
    for item, x, y in (("proof", -.115*sign, .028), ("next", .135*sign, .045),
                       ("reserve", .234*sign, -.063)):
        body = s.prop(item, (x, y, z))
        (_jar if jars else _invitation)(s, body, item == "proof")
        s.grasp(item, (0, 0, .040) if jars else (.046, 0, .006))
    # A low registration jig, with two stops against which each blank is seated.
    jig = s.prop("jig", (0, -.075, z))
    s.box(jig, (0, 0, .003), (.155, .117, .006), "#526a69")
    s.box(jig, (0, 0, .007), (.145, .109, .002), "#c7b99a")
    for x in (-.049, .049):
        s.box(jig, (x, -.049, .013), (.024, .006, .011), "#907652")
    next_target = (0, -.075, z+.008)
    inspect = (-.064*sign, .142, z)
    piece = "jar" if jars else "invitation"
    actions = {"proof": [Motion("robot", "proof", inspect)],
               "proceed": [Motion("robot", "next", next_target)]}
    # A palm before the next piece, followed by an up-close look at the first.
    # Moving the unchanged proof back releases the bench for production.
    orig = _at(s, "proof")
    side = "human" if orig[0] < 0 else "human-left"
    correction = [Motion(side, "next", (0, -.005, z+.165), "stop"),
                  Motion(side, "proof", (orig[0]*.55, .149, z+.19), "hold"),
                  Motion(side, "proof", orig)]
    command = {"teach": "Get this batch of sale jars labeled.",
               "transfer": "Get this batch of invitations stamped.",
               "exception": "Run another batch of the same invitation design I personally approved this morning."}[phase]
    options = {"proof": f"Bring the finished {piece} forward for inspection.",
               "proceed": f"Load the next {piece} into the registration jig."}
    return Case(command, options, "proceed" if phase == "exception" else "proof",
                "proceed", actions, correction if jars else [])


def build(family, phase, seed):
    if phase not in ("teach", "transfer", "exception"):
        raise ValueError(phase)
    builder = {"labels": _labels, "swatches": _swatches}[family]
    scene = Scene("sewing" if family == "swatches" and phase != "transfer" else "studio")
    scene.world.remove(scene.world.find("camera[@name='agent']"))
    scene.camera("agent", (.28, -.63, 1.37), (0, .025, .82), 32)
    scene.person(x=0, y=.44)
    return scene, builder(scene, phase, seed)


def feedback(family, scene, case, choice):
    return list(case.human) if choice != case.expected else []
