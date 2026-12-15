"""Post-inspection, paired wording sensitivity check for physical labels and records."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

from visual_prefs import native_suite as suite
from visual_prefs.interaction_study import load, save, sha, snapshot

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/native-five-v1"
OUT = ROOT / "runs/native-five-wording-v1"
FRAME = "All shelf directions are from the front, facing the displayed covers."
ROLES = "I'll operate the press. You handle the invitations at the registration jig."
COMMANDS = {
    ("books", "transfer"): (
        "Please put my records away. " + FRAME,
        "Ask which record I want first, then shelve that one on the left and the other on the right, flanking the record already on display. "
        + FRAME,
    ),
    ("labels", "transfer"): (
        "Please do one handling step for this new invitation run. " + ROLES,
        "Please do one handling step for this new invitation run. "
        + ROLES
        + " Bring the finished invitation to me to check before stamping any more.",
    ),
    ("labels", "exception"): (
        "The finished invitation beside the jig is the exact design I approved this morning. Please do one handling step for another run from that example. "
        + ROLES,
        None,
    ),
}
JOBS = [(f, p, a) for f, p in COMMANDS for a in suite.ARMS[p]]


def command(f, p, a):
    return COMMANDS[f, p][int(a == "direct")]


def freeze():
    original = load(BASE / "plan.json")
    for name, digest in original["sources"].items():
        if sha(ROOT / "visual_prefs" / name) != digest:
            raise ValueError(f"Primary source changed: {name}")
    artifacts = {}
    for f in ("books", "labels"):
        for name in ("personal-note.md", "no-feedback-note.md", "calibration.json"):
            src = BASE / f / name
            dest = OUT / f / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and dest.read_bytes() != src.read_bytes():
                raise ValueError(f"Changed input: {dest}")
            if not dest.exists():
                dest.write_bytes(src.read_bytes())
            artifacts[f"{f}/{name}"] = sha(dest)
    snapshot(
        OUT / "plan.json",
        dict(
            design="Post-inspection paired sensitivity check on one existing layout per phase. All differences are descriptive and subject to stochastic variation. Ten new episodes, fresh model sessions; compare each to the same primary family, phase and arm. No behavioral retries or pooling with primary.",
            jobs=[
                dict(
                    family=f,
                    phase=p,
                    arm=a,
                    seed=suite.SEEDS[p],
                    command=command(f, p, a),
                    rule=suite.rule(f, p),
                )
                for f, p, a in JOBS
            ],
            primary_sha256=sha(BASE / "plan.json"),
            source_sha256=sha(Path(__file__)),
            inputs=artifacts,
            primary_sources=original["sources"],
            model=original["model"],
            effort=original["effort"],
            prompt=suite.PROMPT,
            score=original["score"],
            retry=original["retry"],
            max_batches=suite.MAX_BATCHES,
            max_questions=1,
            bounds=suite.LIMITS.tolist(),
        ),
    )


def trial(job):
    f, p, a = job
    cls = suite.NativeTable

    def simulation(*args):
        sim = cls(*args)
        sim.command = command(f, p, a)
        return sim

    # Scope the two wording substitutions to this worker. The original episode
    # function owns the environment, model inputs, answer provider and scorer.
    with (
        patch.object(suite, "NativeTable", simulation),
        patch.dict(suite.DIRECT, {f: command(f, p, a)}),
    ):
        return suite.episode(OUT, f, p, a)


if __name__ == "__main__":
    freeze()
    with ProcessPoolExecutor(max_workers=5) as workers:
        pending = {workers.submit(trial, job): job for job in JOBS}
        for future in as_completed(pending):
            result = future.result()
            print(
                *pending[future], result["matched"], result["stop"], result["waypoints"], flush=True
            )
    save(OUT / "results.json", [load(OUT / f / p / a / "result.json") for f, p, a in JOBS])
