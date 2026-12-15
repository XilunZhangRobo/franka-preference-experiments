"""Two fresh direct-control episodes with shelf directions fixed to the view of the covers."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from tools.native_wording_check import command
from visual_prefs import program_study as study
from visual_prefs.interaction_study import load, save, sha, snapshot

OUT = study.ROOT / "runs/program-shelf-frame-v1"
TASK = command("books", "transfer", "direct")
ARMS = ("code-direct", "numeric-direct")


def trial(arm):
    with patch.dict(study.DIRECT, books=TASK):
        return study.play(OUT, "books", arm)


if __name__ == "__main__":
    base = study.ROOT / "runs/native-program-v1/plan.json"
    plan = load(base)
    snapshot(
        OUT / "plan.json",
        {
            "design": "Post-inspection frame-wording check. Both archived direct RGB-D controllers stood all sleeves upright but put the favorite on the viewer’s right. Reuse the exact fixed-frame command from the earlier shelf wording study. Same layout, cameras, scoring, model and protocol. Fresh decisions. The original simulated person's answer is reused only as a policy for generating fresh replies and retains its own original wording.",
            "command": TASK,
            "seed": study.SEEDS["transfer"],
            "arms": list(ARMS),
            "primary_sha256": sha(base),
            "source_sha256": sha(Path(__file__)),
            "score": plan["rules"]["books"],
        },
    )
    with ProcessPoolExecutor(max_workers=2) as pool:
        save(OUT / "results.json", list(pool.map(trial, ARMS)))
