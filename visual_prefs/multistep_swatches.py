"""Fabric sample boards on a low display stand facing the seated observer.

The woven threads, printed supplier tickets, paperboard and pull tabs are
procedural render geometry. The backing and tabs provide rigid contact surfaces.
"""

import numpy as np

from . import textile
from .cartesian_pilot import prepare_paper
from .five_craft import build as craft_scene
from .scene import fmt


def _herringbone(scene):
    # A broken twill reverses the direction of the diagonal floats every 8 mm.
    row, col = np.mgrid[:405, :670]
    warp, weft = col / 2.1, row / 2.3
    direction = np.where((col // 40) % 2, 1, -1)
    on_top = (np.floor(warp) + direction * np.floor(weft)) % 4 < 2
    yarn = np.where(on_top, np.sin(np.pi * warp)**2, np.sin(np.pi * weft)**2)
    colors = np.where(on_top[..., None], [73, 110, 102], [151, 166, 139])
    return textile._texture(scene, "sage_herringbone", colors + 16 * (yarn[..., None] - .5))


def build(seed):
    scene, _ = craft_scene("swatches", "teach", seed)
    prepare_paper(scene)
    z = scene.table_z
    scene.world.remove(scene.world.find("camera[@name='agent']"))
    scene.camera("agent", (.69, -.16, 1.42), (0, 0, .80), 37)
    scene.camera("matt", (0, .34, 1.24), (0, .037, z + .075), 51)
    stand = scene.box(scene.world, (0, .044, z + .013), (.365, .145, .026), "#946d48")
    stand.attrib.update(name="sample_plinth", contype="1", conaffinity="1")
    edge = scene.box(scene.world, (0, .125, z + .1125), (.385, .014, .225), "#69513e")
    edge.attrib.update(name="opaque_edge", contype="1", conaffinity="1")
    # The fascia belongs to Matt's higher comparison surface. The agent stages
    # samples on the lower stand before placing them on this upper surface.
    upper = scene.box(scene.world, (0, .196, z + .216), (.385, .138, .018), "#ad8b69")
    upper.attrib.update(name="comparison_top", material="grain", contype="1", conaffinity="1")
    for x in (-.076, .076):
        leg = scene.box(scene.world, (x, .245, z + .1035), (.019, .019, .207), "#856b53")
        leg.attrib.update(contype="1", conaffinity="1")
    for i in range(2):
        name = f"sample{i}"
        scene.props[f"strip{i}"].find("geom").set("size", ".069 .022 .0025")
        strip = scene.props[f"strip{i}"]
        strip.findall("geom")[-1].set("pos", "0 0 .014")
        strip.findall("geom")[-1].set("size", ".010 .0095 .009")
        scene.grasp(f"strip{i}", (0, 0, .016))
        card = scene.props[name]
        x, y, _ = map(float, card.get("pos").split())
        card.set("pos", fmt((x, y, z + .026)))
        card.set("quat", "0 0 0 1")
        for ridge in card.findall("geom[@type='capsule']"):
            card.remove(ridge)
        face = card.findall("geom")[1]
        face.set("pos", "0 -.016 .0049")
        face.attrib.update(rgba="1 1 1 1", material=(_herringbone(scene) if i == 0 else textile.cotton(scene)))
        ticket = card.findall("geom")[-1]
        ticket.set("name", f"supplier_ticket{i}")
        ticket.set("pos", "0 .041 .0045")
        # A folded retaining lip at the outer edge stops the loose cover
        # creeping downhill while the gripper transports the board.
        lip = scene.box(card, (0, .064, .0065), (.142, .003, .007), "#b9a27d")
        lip.attrib.update(contype="1", conaffinity="1", mass=".002")
        # An upright webbing loop near the balance point keeps the board level.
        tab = scene.box(card, (0, .004, .020), (.030, .012, .028), "#795538")
        tab.attrib.update(name=f"sample_tab{i}", mass=".004", contype="1", conaffinity="1",
                          friction="1.2 .005 .0001")
        tab.attrib.update(group="3", rgba="0 0 0 0")
        # The continuous proxy supports pinching the two stitched sides. The
        # rounded strip turns over at each end, leaving air beneath its crown.
        for xx in (-.012, .012):
            upright = scene.rod(card, (xx, .004, .006), (xx, .004, .028), .004, "#836743")
            upright.set("mass", "0")
        crown = scene.box(card, (0, .004, .029), (.029, .009, .005), "#94795a")
        crown.set("mass", "0")
        scene.grasp(name, (0, .004, .024))
    return scene, "Help me choose between these fabrics."
