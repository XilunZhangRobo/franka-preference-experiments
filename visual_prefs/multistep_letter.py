"""Coffee service with an illustrated, handwritten-style family postcard."""

from pathlib import Path

from PIL import Image

from .multistep_kitchen import coffee


def build(seed):
    scene, command = coffee(seed)
    # The original paper free body and the hand's contact solver are shared.
    # Its render mesh and contact box scale together to a 140 x 90 mm postcard.
    body = scene.props["wedding_print"]
    body.set("euler", "0 0 1.43")
    card = body.find("geom")
    # With the tray across the table, this side shows the fingertips and the
    # postcard together as the cup leaves the tray.
    scene.world.remove(scene.world.find("camera[@name='agent']"))
    scene.camera("agent", (-0.62, 0.12, 1.45), (0, 0, 0.785), 36)
    card.set("size", ".070 .045 .001")
    asset = Path(__file__).with_name("data") / "household" / "coastal_postcard.png"
    with Image.open(asset) as image:
        scene._texture(
            "coastal_postcard", image.transpose(Image.Transpose.ROTATE_180), fingerprint=True
        )
    card.set("material", "coastal_postcard")
    return scene, command
