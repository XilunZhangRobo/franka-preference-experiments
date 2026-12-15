import json
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from html.parser import HTMLParser
from pathlib import Path

import imageio_ffmpeg

from tools.native_suite_report import APPENDICES, CONDITIONS, FAMILIES, Report


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []

    def handle_starttag(self, tag, attrs):
        self.targets.extend(v for k, v in attrs if k in ("href", "src"))


class NativeSuiteReportTest(unittest.TestCase):
    def test_complete_extracted_bundle(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "native-five-v1"
            run.mkdir()
            rules = {f: {p: "Physical score" for p in CONDITIONS} for f in FAMILIES}
            (run / "plan.json").write_text(json.dumps({"rules": rules}))
            (run / "interpretation.md").write_text("A < B\n\nSecond paragraph.")
            clip = root / "source.mp4"
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=blue:s=32x32:r=6:d=1",
                    "-threads",
                    "1",
                    str(clip),
                ],
                check=True,
            )
            for family in FAMILIES:
                source = (
                    root / "five-study-v2" / ("supplement/game" if family == "game" else family)
                )
                source.mkdir(parents=True)
                shutil.copyfile(clip, source / "feedback-segment.mp4")
                for phase, arms in CONDITIONS.items():
                    for arm in arms:
                        folder = run / family / phase / arm
                        for sub in ("final", "turn-01/images", "turn-01/model"):
                            (folder / sub).mkdir(parents=True)
                        for sub in ("final", "turn-01/images"):
                            for view in ("metric", "agent"):
                                (folder / sub / f"{view}.jpg").write_bytes(view.encode())
                        (folder / "execution.mp4").write_bytes(b"robot")
                        (folder / "turn-01/model/input.json").write_text('{"context":{}}')
                        (folder / "turn-01/model/reply.json").write_text('{"done":true}')
                        result = dict(
                            family=family,
                            phase=phase,
                            arm=arm,
                            command="Pick & place",
                            note="Keep <this>." if arm == "matched" else "",
                            task_complete=True,
                            preference_match=arm != "cold",
                            matched=arm != "cold",
                            measures={"mm": 1},
                            questions=[],
                            batches=1,
                            waypoints=3,
                            stop="done",
                        )
                        (folder / "result.json").write_text(json.dumps(result))
            for appendix in APPENDICES.values():
                for family, phases in appendix.trials.items():
                    for phase, arms in phases.items():
                        for arm in arms:
                            relative = Path(family) / phase / arm
                            shutil.copytree(run / relative, root / appendix.directory / relative)
            dest = root / "report"
            archive = Report(run, dest).write()
            with zipfile.ZipFile(archive) as z:
                self.assertIsNone(z.testzip())
                z.extractall(root / "fresh")
            extracted = root / "fresh" / dest.name
            pages = list(extracted.rglob("*.html"))
            self.assertEqual(len(pages), 56)
            for page in pages:
                links = Links()
                links.feed(page.read_text())
                for url in links.targets:
                    self.assertFalse(Path(url).is_absolute())
                    self.assertTrue((page.parent / url).is_file(), f"{page} -> {url}")
            self.assertIn(
                "Keep &lt;this&gt;.", (extracted / "photo/transfer-matched.html").read_text()
            )
            self.assertIn("A &lt; B", (extracted / "index.html").read_text())
            self.assertEqual(len(list((extracted / "media").glob("*.jpg"))), 2)
