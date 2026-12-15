"""Render one immutable camera observation for the five-family experiment."""

import argparse
from importlib import import_module
from pathlib import Path

from .study import new_directory, render, write_json

FAMILIES = {
    "photo": "five_photo_game",
    "books": "five_shelf",
    "swatches": "five_craft",
    "labels": "five_craft",
    "game": "five_photo_game",
}


def family_module(family):
    return import_module(f".{FAMILIES[family]}", __package__)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("family", choices=FAMILIES)
    parser.add_argument("phase", choices=("teach", "transfer", "exception"))
    parser.add_argument("seed", type=int)
    parser.add_argument("choice")
    parser.add_argument("cue", choices=("silent", "intervene"))
    parser.add_argument("--cost", action="store_true")
    args = parser.parse_args()
    mod = import_module(".five_cost", __package__) if args.cost else family_module(args.family)
    scene, case = mod.build(args.family, args.phase, args.seed)
    corrected = args.cue == "intervene"
    if corrected and (args.phase != "teach" or args.choice == case.expected):
        raise ValueError("An intervention needs a teaching mismatch.")
    if corrected:
        case.human = mod.feedback(args.family, scene, case, args.choice)
    with new_directory(args.folder) as output:
        packet, trace = render(
            scene,
            case,
            output / "view",
            size=(640, 480),
            fps=6,
            camera="agent",
            profile=None,
            renderer="blender-cycles",
            samples=12,
            device="CPU",
            choice=None if args.choice == "initial" else args.choice,
            teach=corrected,
            visible=corrected,
            motion_player=getattr(mod, "play", None),
        )
        write_json(output / "view" / "packet.json", packet)
        write_json(output / "measurement.json", trace)


if __name__ == "__main__":
    main()
