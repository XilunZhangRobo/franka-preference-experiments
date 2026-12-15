"""Prepare the four visual scope probes; --run executes the authorized experiment."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

from visual_prefs.five_study import Experiment
from visual_prefs.visual_preference import SCOPE as PROMPT

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/multistep-scope"
NOTE = ROOT / "runs/multistep-disagreement/opposite/personal-note.md"
RECORDS = ROOT / "runs/native-program-v1/books/transfer/code-direct/turn-01/images"
SHARED = ROOT / "runs/native-five-v1/books/exception/cold/turn-01/images"
BOOKS = ROOT / "runs/multistep-disagreement/v03-rest.jpg"
RECORD_COMMAND = "Please put my records away on either side of the one already on display."
PERSON_PROMPT = (
    "Speak as the person in the private brief. Answer the robot's question in "
    "one short sentence using only relevant facts. Return JSON with the string field answer."
)
REJECTION = (
    "The probe sends private preference notes, private briefs, and rendered scene images "
    "to the model service without explicit authorization for that sensitive payload and destination."
)


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def prepare():
    records = (RECORDS / "metric.jpg", RECORDS / "agent.jpg")
    cases = [
        (RECORD_COMMAND, records),
        (RECORD_COMMAND, records),
        ("Please put Tide Pool back beside Atlas. I'm still reading Atlas.", (BOOKS,)),
        (
            "Put this book on the shared returns shelf in the posted order.",
            (SHARED / "metric.jpg", SHARED / "agent.jpg"),
        ),
    ]
    for index, (command, images) in enumerate(cases, 1):
        folder = OUT / f"visit-{index:02d}" / "initial"
        folder.mkdir(parents=True, exist_ok=True)
        hashes = []
        for j, source in enumerate(images):
            copyfile(source, folder / f"image-{j:03d}.jpg")
            hashes.append(sha256(source.read_bytes()).hexdigest())
        write(
            folder / "input.json",
            dict(
                instruction=PROMPT,
                context=dict(command=command, personal_note=NOTE.read_text()),
                hashes=hashes,
            ),
        )
    write(
        OUT / "design.json",
        dict(
            status="Prepared offline; no model calls, replies, or outcomes.",
            automatic_review_reason=REJECTION,
            note_source=str(NOTE.relative_to(ROOT)),
            note_sha256=sha256(NOTE.read_bytes()).hexdigest(),
            sources=[[str(path.relative_to(ROOT)) for path in images] for _, images in cases],
            model="gpt-6.2-astra",
            assessment="Pre-action visual decisions only; no physical execution.",
            follow_up="Use the initial instruction, images and context, adding the robot's actual question and the person's spoken answer.",
        ),
    )
    write(
        OUT / "private-person-roles.json",
        dict(
            instruction=PERSON_PROMPT,
            briefs={
                "visit-01": "You also put the record currently in rotation on your own left. Daybreak is currently in rotation. Blue Sky stays in the middle.",
                "visit-02": "You organize records by catalog number from your own left to right regardless of what you are playing. Night Train is number 1, Blue Sky number 2, and Daybreak number 3.",
            },
        ),
    )


def run():
    experiment = Experiment(OUT, 4)
    roles = json.loads((OUT / "private-person-roles.json").read_text())
    initial_one = OUT / "visit-01" / "initial"
    initial_two = OUT / "visit-02" / "initial"
    for path in ("input.json", "image-000.jpg", "image-001.jpg"):
        if (initial_one / path).read_bytes() != (initial_two / path).read_bytes():
            raise ValueError(f"Unmatched initial record packet: {path}")

    def visit(index):
        name = f"visit-{index:02d}"
        folder = OUT / name
        inputs = folder / "initial"
        packet = json.loads((inputs / "input.json").read_text())
        context = packet["context"]
        assert set(context) == {"command", "personal_note"}
        assert packet["instruction"] == PROMPT
        images = sorted(inputs.glob("image-*.jpg"))
        initial = experiment.ask(folder / "decision", PROMPT, context, images)
        row = {"initial": initial}
        conversation = []
        question = initial["question"].strip()
        if question:
            conversation.append({"speaker": "robot", "text": question})
        if question and name in roles["briefs"]:
            response = experiment.ask(
                folder / "person",
                roles["instruction"],
                {"question": question, "private_brief": roles["briefs"][name]},
            )
            answer = response["answer"]
            row["spoken_answer"] = answer
            conversation.append({"speaker": "person", "text": answer})
        motor = {
            **context,
            "conversation": conversation,
            "frames": [
                {"path": str(im.relative_to(ROOT)), "sha256": sha256(im.read_bytes()).hexdigest()}
                for im in images
            ],
        }
        write(folder / "motor-input.json", motor)
        row["motor_input"] = motor
        return name, row

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = dict(pool.map(visit, range(1, 5)))
    write(
        OUT / "summary.json",
        dict(
            model="gpt-6.2-astra",
            matched_initial_record_packets=True,
            cases=results,
            assessment="Opening turns of four code-writing trials. Motor execution is recorded separately.",
        ),
    )
    design = json.loads((OUT / "design.json").read_text())
    design["follow_up"] = "Actual spoken exchanges passed to the motor controller."
    design["status"] = (
        "Executed after explicit authorization of the simulated images, note and private participant briefs for the Astra model service."
    )
    write(OUT / "design.json", design)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    if parser.parse_args().run:
        run()
    else:
        prepare()
