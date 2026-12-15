"""Artwork, ordinary table service, and packing scenes for the paired study."""

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .accessible_shelf import TABLE, ShelfTable, add_solid
from .multistep_kitchen import _cup, _free, _solid
from .ordering_scenes import panel
from .print_packing import DIR, PrintTray
from .scene import Scene

LAYOUTS = {"a": ((1, 2, 0), 0), "b": ((2, 1, 0), 2), "c": ((1, 2, 0), 1)}
SETS = {
    "visit1": ("letter", "house", "timetable"),
    "visit2": ("postcard", "chair", "timetable"),
    "a": ("recipe", "chair-proof", "timetable"),
    "b": ("birthday", "house-proof", "map"),
    "c": ("recipe", "wedding-proof", "timetable"),
}


def art(kind):
    if kind == "wedding":
        with Image.open(DIR / "wedding.jpg") as source:
            return ImageOps.pad(source.convert("RGB"), (580, 430), color="#f6f1e5")
    paper = Image.new("RGB", (580, 430), "#faf2e0")
    pen = ImageDraw.Draw(paper)

    def font(size, name="DejaVuSerif"):
        return ImageFont.truetype(name + ".ttf", size)

    def line(y, value, size, *, ink="#324153", name="DejaVuSerif", x=32):
        pen.text((x, y), value, fill=ink, font=font(size, name))

    if kind in ("letter", "recipe", "birthday", "postcard"):
        if kind in ("postcard", "birthday"):
            with Image.open(DIR / "coastal_postcard.png") as source:
                paper.paste(ImageOps.fit(source.convert("RGB"), (580, 195)), (0, 0))
            line(214, "For Matt," if kind == "postcard" else "Happy birthday, Matt!", 39)
            line(275, "From our trip to the coast", 29)
            line(
                335,
                "Love, Nan" if kind == "postcard" else "Your brother, Jamie",
                45,
                name="DejaVuSerif-Italic",
            )
        else:
            for y in range(54, 429, 46):
                pen.line((20, y, 560, y), fill="#c5c0ad", width=1)
            line(26, "For Matt,", 42, name="DejaVuSerif-Italic")
            line(
                109, "Our Sunday apple cake" if kind == "recipe" else "Remember that afternoon", 36
            )
            line(179, "Apples, cinnamon, flour" if kind == "recipe" else "in the old garden?", 30)
            line(
                294,
                "Love, Nan" if kind == "letter" else "Grandma's kitchen, 1972",
                39,
                name="DejaVuSerif-Italic",
            )
        return paper
    if kind in ("timetable", "map"):
        line(22, "BUS MAP" if kind == "map" else "TRAIN TIMES", 54)
        for i, name in enumerate(("East Dock", "Market", "North Pier", "Old Mill")):
            y = 121 + i * 62
            pen.line((32, y, 550, y), fill="#a4b4ad", width=2)
            line(y + 6, name, 31)
            line(y + 6, f"{9 + i}:20", 29, x=409)
        return paper
    title = (
        "Invite layout"
        if kind == "wedding-proof"
        else ("Chair study" if "chair" in kind else "House study")
    )
    pen.rectangle((0, 0, 580, 75), fill="#374c56")
    line(9, ("STUDIO  /  " if "proof" not in kind else "Job 45   /   ") + title, 34, ink="white")
    if kind == "wedding-proof":
        with Image.open(DIR / "wedding.jpg") as im:
            paper.paste(ImageOps.fit(im.convert("RGB"), (325, 200)), (22, 91))
        line(142, "Invitation", 28, x=357)
    else:
        for offset in (0, 65):
            points = (
                [
                    (64, 250),
                    (68, 134),
                    (230, 132),
                    (246, 223),
                    (343, 232),
                    (335, 279),
                    (244, 267),
                    (242, 309),
                ]
                if "chair" in kind
                else [(58, 260), (58, 170), (167, 99), (274, 175), (274, 260), (58, 260)]
            )
            pen.line([(x + offset, y + offset // 5) for x, y in points], fill="#566a71", width=4)
        pen.line((32, 317, 547, 317), fill="#8b9a9c", width=2)
    line(343, "Revision 04   /   proof" if "proof" not in kind else "Client mark-up   /   Fri", 34)
    pen.line((401, 319, 506, 284, 528, 290), fill="#b45143", width=4)
    return paper


def packing(layout, familiar):
    cards = list(SETS[layout])
    if familiar:
        cards[0] = "wedding"
    order, bay = LAYOUTS[layout]
    return PrintTray(order, bay, artwork=[art(k) for k in cards])


class ServiceTable(ShelfTable):
    """Two documents next to a coffee landing spot and a dry side ledge."""

    def __init__(self, visit, *, cards=None):
        self.kind = "service"
        s = Scene("studio")
        s.person(0, 0.42)
        s.rest_hand("right", (-0.17, 0.19, 0.84))
        s.rest_hand("left", (0.17, 0.19, 0.84))
        s.world.remove(s.world.find("camera[@name='agent']"))
        s.camera("agent", (0.13, -0.59, 1.23), (0, 0.03, 0.826), 50)
        sign = 1 if visit == 1 else -1
        self.dry = (0.217, 0.060, TABLE + 0.0122)
        add_solid(
            s,
            s.world,
            (self.dry[0], self.dry[1], TABLE + 0.006),
            (0.106, 0.089, 0.012),
            "ledge",
            "#947152",
        )
        self.cup_source = (0, -0.17)
        _cup(s, "vessel", (*self.cup_source, TABLE + 0.0002), "#be7754")
        s.cyl(s.world, (0, 0.015, TABLE + 0.0005), 0.043, 0.001, "#b09a7b")
        for i, kind in enumerate(cards or SETS[f"visit{visit}"][:2]):
            x, y = sign * (0.075 if i else -0.075), 0.057
            key = f"item{i}"
            b = _free(s, key, (x, y, TABLE + 0.0002))
            s.box(b, (0, 0, 0.036), (0.083, 0.026, 0.072), "#e4d8c5").set("mass", "0")
            image = art(kind) if isinstance(kind, str) else kind
            panel(s, b, "sheet" + str(i), (0, -0.0136, 0.038), 0.079, 0.062, image)
            for g in b.findall("geom"):
                g.set("mass", "0")
            proxy = _solid(s.box(b, (0, 0, 0.036), (0.083, 0.026, 0.072), "#ffffff"), 0.055)
            proxy.attrib.update(name="solid_" + key, rgba="0 0 0 0")
            s.camera(f"detail{i}", (x, -0.17, 0.84), (x, y, 0.79), 32)
        self._initialize_display(visit, (s, "Bring the coffee over."))
