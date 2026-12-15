"""Click through every trial and play each clip from a freshly extracted native report."""

import argparse
import json
import tempfile
import zipfile
from html.parser import HTMLParser
from pathlib import Path

from five_browser_smoke import ELEMENT, firefox
from native_suite_report import APPENDICES, CONDITIONS, FAMILIES


class References(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attrs):
        self.paths.extend(value for key, value in attrs if key in ("src", "href"))


def inspect(archive, work):
    extracted = work / "extracted"
    with zipfile.ZipFile(archive) as z:
        for entry in z.namelist():
            if not (extracted / entry).resolve().is_relative_to(extracted):
                raise ValueError(f"Invalid ZIP member {entry}")
        z.extractall(extracted)
    (index,) = extracted.glob("*/index.html")
    root = index.parent
    pages = list(root.rglob("*.html"))
    for page in pages:
        refs = References()
        refs.feed(page.read_text())
        for path in refs.paths:
            relative = Path(path.split("#")[0])
            target = (page.parent / relative).resolve()
            if relative.is_absolute() or not target.is_relative_to(root) or not target.is_file():
                raise ValueError(f"Unusable relative link at {page}: {path}")
    playback = []
    with firefox(work) as wd:

        def click(url):
            selector = f'a[href="{url}"]'
            element = wd("POST", "/element", {"using": "css selector", "value": selector})[ELEMENT]
            wd("POST", f"/element/{element}/click", {})

        def play(expected):
            actual = wd("GET", "/url")
            if actual != expected.as_uri():
                raise ValueError(f"Navigation mismatch for {expected}: {actual}")
            result = wd(
                "POST",
                "/execute/async",
                {
                    "args": [],
                    "script": """
                const finish = arguments[arguments.length - 1];
                const v = document.querySelector('video');
                if (!v || !v.src.startsWith('file:')) {
                    finish({error:'missing local video'}); return;
                }
                v.scrollIntoView({block:'center'});
                const timer = setTimeout(() => finish({error:v.error?.message || 'playback timeout',
                    ready:v.readyState,time:v.currentTime,duration:v.duration,paused:v.paused,
                    width:v.videoWidth}),22000);
                v.muted = true;
                const progress = () => {
                    if (v.currentTime > 0.1 && v.videoWidth && Number.isFinite(v.duration)) {
                        clearTimeout(timer);
                        v.removeEventListener('timeupdate',progress);
                        v.pause();
                        finish({duration_s:v.duration, width:v.videoWidth, height:v.videoHeight,
                                played_s:v.currentTime});
                    }
                };
                v.addEventListener('timeupdate',progress);
                v.play().catch(e => {clearTimeout(timer); finish({error:String(e)});});
                """,
                },
            )
            if "error" in result:
                raise RuntimeError(f"{expected}: {result}")
            playback.append({"page": str(expected.relative_to(root)), **result})

        wd("POST", "/url", {"url": index.as_uri()})
        for family in FAMILIES:
            click(f"{family}/index.html")
            family_index = root / family / "index.html"
            play(family_index)
            for phase, arms in CONDITIONS.items():
                for arm in arms:
                    filename = f"{phase}-{arm}.html"
                    click(filename)
                    play(root / family / filename)
                    click("index.html")
            click("../index.html")
        for key, appendix in APPENDICES.items():
            if not (root / f"{key}.html").is_file():
                continue
            click(f"{key}.html")
            for family, phases in appendix.trials.items():
                for phase, arms in phases.items():
                    for arm in arms:
                        trial = f"{family}/{key}-{phase}-{arm}.html"
                        click(trial)
                        play(root / trial)
                        click(f"../{key}.html")
            click("index.html")
    return {"pages_checked": len(pages), "clips_played": len(playback), "playback": playback}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--work-root",
        type=Path,
        default=Path.cwd(),
        help="Writable non-hidden location visible to Firefox snap.",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(
        prefix="native-browser-", dir=args.work_root.resolve()
    ) as path:
        print(json.dumps(inspect(args.archive, Path(path)), indent=2))
