"""Start, render or run a written Franka program on multistep development scenes."""

import argparse
import json
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import mujoco
import numpy as np
from PIL import Image

from .cartesian_camera import DepthView
from .cartesian_pilot import SIZE, Table, validate
from .cartesian_program import PROGRAM_GUIDE, execute
from .five_study import Experiment
from .interaction_study import ANSWER, save
from .native_suite_env import LIMITS
from .program_study import pixel_ruler
from .visual_preference import QUESTION_GUIDANCE

BUILDERS = {
    "game": ("multistep_game", "build"),
    "quilt": ("multistep_quilt", "build"),
    "books": ("multistep_books", "build"),
    "books-near": ("multistep_books", "build_near"),
    "fabrics": ("multistep_swatches", "build"),
    "coffee": ("multistep_kitchen", "coffee"),
    "coffee-letter": ("multistep_letter", "build"),
    "preserves": ("multistep_kitchen", "preserves"),
}

LEGACY_CLARIFICATION_GUIDANCE = (
    "When the preference is clear, act. When you have a plausible but uncertain "
    "interpretation, try a reasonable, reversible action and leave the person a natural "
    "opportunity to intervene. Reserve a short question for genuinely ambiguous guidance. "
    "Consider how costly a mistaken guess would be and how easily the person could correct it. "
    "Uncertainty by itself is ordinary. A quiet response does not update personal memory."
)


class MultistepTable(Table):
    metric_fovy = 52

    def __init__(self, family, seed):
        module, builder = BUILDERS[family]
        build = getattr(import_module("." + module, __package__), builder)
        super().__init__(seed, prepared=build(seed))
        if family in ("coffee", "coffee-letter"):
            from .multistep_photo_intervention import CoffeeIntervention

            self.intervention = CoffeeIntervention(self)
            self.observe_step = self.intervention.step


def run_program(sim, source, out):
    """Run one snippet on a captured RGB-D observation, logging any partial motion."""
    camera = DepthView(sim)
    for view in ("metric", "agent"):
        camera.sample(view, 0, 0)
    (out / "executed.py").write_text(source)
    history = []
    samples = []

    def move(*pose):
        validate({"waypoints": [list(pose)], "done": False}, LIMITS)
        reached = sim.move(pose)
        history.append(dict(command=list(pose), achieved=reached))
        return reached

    def sample(view, u, v):
        if len(samples) >= 24:
            raise ValueError("At most 24 depth queries per snippet")
        xyz = camera.sample(view, u, v)
        point = None if xyz is None else [round(a, 2) for a in xyz]
        samples.append(dict(view=view, u=u, v=v, xyz=point))
        return point

    try:
        result = execute(
            source, move=move, state=lambda: sim.state().round(2).tolist(), surface=sample
        )
        return dict(log=result["log"], moves=len(history), samples=samples)
    finally:
        save(out / "motion.json", history)
        save(out / "depth.json", samples)


def control(sim, args, *, initial_layout=None, episode_record=""):
    sim.record(args.out)
    if args.family == "game":
        from .multistep_game import capture_layout, measurements

        if initial_layout is None:
            initial_layout = capture_layout(sim)
    exp = Experiment(args.out, 1) if args.astra else None
    history = []
    instruction = (
        "Operate the simulated Franka for the supplied task. The two current RGB images "
        "are overhead (metric) and oblique (agent). Cyan ticks are pixel coordinates. "
        "The overhead white grid is in millimetres at tabletop height. World +x is "
        "image right, +y is up, z is height above the tabletop. Zero rotation points "
        "the gripper down, closing along y. A depth query measures XYZ in mm at a "
        "visible pixel from the current snapshot. Query up to 24 points per snippet. "
        "After each snippet you receive the next images and your own results. "
        'Return {"program":"..."} to run Python or {"done":true} to finish. Position is '
        "in millimetres, roll/pitch/yaw in degrees, and gap is the aperture in millimetres. "
        "There are at most eight snippets. " + PROGRAM_GUIDE
    )
    if args.resume_command:
        instruction += (
            " You can optionally include an episode_record string with a program or done. "
            "It replaces your working note for this task. A controller at a later visit "
            "can read this note. There is a 4000-character limit."
        )
    note = args.note.read_text() if args.note else ""
    scope_brief = getattr(args, "scope_person_brief", None)
    person_brief = scope_brief or args.person_brief
    conversation = []
    if person_brief:
        guidance = QUESTION_GUIDANCE if scope_brief else LEGACY_CLARIFICATION_GUIDANCE
        instruction += ' You may also return {"question":"..."} once. ' + guidance
    stop = "snippet budget"
    for i in range((8 + bool(person_brief)) if exp is not None else 1):
        if len(history) == 8:
            break
        turn = args.out / f"turn-{i + 1:02d}"
        images = sim.observe(turn / "before")
        pixel_ruler(images)
        if exp is not None:
            context = dict(
                command=sim.command,
                personal_note=note,
                bounds=LIMITS.tolist(),
                state=sim.state().tolist(),
                previous_turns=history,
            )
            if args.resume_command:
                context["episode_record"] = episode_record
            if person_brief:
                context.update(question_available=not conversation, conversation=conversation)
            packet = dict(exp.ask(turn / "model", instruction, context, images))
            if person_brief and set(packet) == {"question"}:
                question = packet["question"]
                if conversation or not isinstance(question, str) or not question.strip():
                    stop = "invalid clarification"
                    break
                reply = exp.ask(
                    turn / "person",
                    ANSWER,
                    {"private_brief": person_brief.read_text(), "question": question},
                )
                if not isinstance(reply.get("answer"), str) or not reply["answer"].strip():
                    raise ValueError("The person agent returned an empty clarification")
                conversation.append(dict(question=question, answer=reply["answer"]))
                save(args.out / "conversation.json", conversation)
                if scope_brief:
                    (args.out / "clarified-note.md").write_text(
                        note
                        + f"\nClarification during this task\n\nAsked: {question}\nMatt answered: {reply['answer']}\n"
                    )
                continue
            if args.resume_command and "episode_record" in packet:
                candidate = packet.pop("episode_record")
                if not isinstance(candidate, str) or len(candidate) > 4000:
                    stop = "invalid episode record"
                    break
                episode_record = candidate
                (turn / "episode-record.md").write_text(episode_record)
            if packet == {"done": True}:
                stop = "model finished"
                break
            if set(packet) != {"program"} or not isinstance(packet["program"], str):
                stop = "invalid model response"
                break
            source = packet["program"]
        else:
            source = args.program.read_text()
            stop = "replay complete"
        try:
            feedback = run_program(sim, source, turn)
        except (ValueError, ArithmeticError, TypeError, IndexError, KeyError) as error:
            save(turn / "error.json", {"error": str(error)})
            if exp is None:
                raise
            feedback = {"error": str(error)}
        history.append(dict(program=source, feedback=feedback))
        save(turn / "feedback.json", feedback)
    sim.advance(250)
    sim.observe(args.out / "after")
    # Independent physical evidence. Never include evaluator poses in a controller turn.
    save(
        args.out / "terminal-props.json",
        {
            name: dict(
                initial_xyz_m=sim.initial[name].tolist(),
                final_xyz_m=sim.d.body(name).xpos.tolist(),
                up_axis_z=float(sim.d.body(name).xmat[8]),
            )
            for name in sim.names
        },
    )
    if args.family == "game":
        save(args.out / "game-measurements.json", measurements(sim, initial_layout))
    save(args.out / "program-result.json", dict(stop=stop, executed_snippets=len(history)))
    if args.family in ("coffee", "coffee-letter"):
        # Held privately until the trial ends. No object poses enter an Astra request.
        coasters = np.array([sim.d.geom(f"coffee_coaster{i}").xpos[:2] for i in range(3)])
        cups = [sim.d.body(f"cup{i}") for i in range(3)]
        save(
            args.out / "coffee-measurements.json",
            dict(
                intervention_events=sim.intervention.events,
                cup_to_coaster_center_mm=[
                    np.round(1000 * np.linalg.norm(coasters - cup.xpos[:2], axis=1), 1).tolist()
                    for cup in cups
                ],
                cup_up_axis_z=[round(float(cup.xmat[8]), 3) for cup in cups],
                tray_displacement_mm=np.round(
                    1000 * (sim.d.body("serving_tray").xpos - sim.initial["serving_tray"]), 1
                ).tolist(),
            ),
        )
    if args.resume_command:
        (args.out / "episode-record.md").write_text(episode_record)
    return episode_record, initial_layout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=BUILDERS)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--command", help="Override the public household command for a development probe"
    )
    parser.add_argument("--seed", type=int, default=203)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--program", type=Path, help="Execute one bounded Python program")
    mode.add_argument("--astra", action="store_true", help="Have a fresh Astra write and run code")
    parser.add_argument(
        "--note", type=Path, help="Written context for an Astra run, empty by default"
    )
    parser.add_argument(
        "--legacy-person-brief",
        dest="person_brief",
        type=Path,
        help="Reproduce the earlier decision-ambiguity pilot. Current studies handle questions "
        "at visual review or before transferring a narrow personal preference.",
    )
    parser.add_argument(
        "--scope-person-brief",
        type=Path,
        help="Private simulated-person context for one optional clarification during live control",
    )
    parser.add_argument(
        "--resume-command",
        help="Issue a second command to a fresh controller "
        "on the same physical scene, carrying only the optional notes forward",
    )
    parser.add_argument("--camera", default="agent")
    parser.add_argument(
        "--cycles", action="store_true", help="Render a Cycles still from simulator state"
    )
    parser.add_argument(
        "--size", nargs=2, type=int, default=[1280, 960], metavar=("WIDTH", "HEIGHT")
    )
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument(
        "--device", choices=("CPU", "CUDA", "OPTIX", "HIP", "ONEAPI", "METAL"), default="CPU"
    )
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.scope_person_brief and (not args.astra or args.person_brief):
        parser.error("Live clarification requires --astra, with the legacy pilot disabled")
    if (args.note or args.resume_command or args.person_brief) and not args.astra:
        parser.error("Personal context, clarification and a second visit require --astra")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Choose an empty output directory for a new scene or program execution")
    if min(*args.size, args.samples, args.threads) < 1:
        parser.error("Image dimensions, samples and threads must be positive")
    args.out.mkdir(exist_ok=True, parents=True)
    sim = MultistepTable(args.family, args.seed)
    try:
        if args.command:
            sim.command = args.command
        info = dict(
            family=args.family,
            seed=args.seed,
            command=sim.command,
            camera=args.camera,
            mujoco=mujoco.__version__,
        )
        if args.cycles:
            from .cycles import Cycles

            with TemporaryDirectory() as tmp:
                ctx = SimpleNamespace(model=sim.m, data=sim.d)
                renderer = Cycles(sim.scene, ctx, args, Path(tmp))
                info["projection_error_px"] = renderer.frame(args.out.resolve() / "start.png")
            info.update(renderer="Cycles", samples=args.samples, size=args.size, device=args.device)
        else:
            with mujoco.Renderer(sim.m, height=SIZE[1], width=SIZE[0]) as renderer:
                renderer.update_scene(sim.d, camera=args.camera)
                Image.fromarray(renderer.render()).save(args.out / "start.png")
            info.update(renderer="MuJoCo", size=SIZE)
        (args.out / "scene.json").write_text(json.dumps(info, indent=2) + "\n")
        if args.program or args.astra:
            episode_record, initial_layout = control(sim, args)
            if args.resume_command:
                sim.close()
                sim.writer = sim.renderer = None
                resume = argparse.Namespace(**vars(args))
                resume.out = args.out / "resume"
                resume.out.mkdir()
                sim.command = args.resume_command
                control(sim, resume, initial_layout=initial_layout, episode_record=episode_record)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
