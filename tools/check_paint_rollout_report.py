"""Open, navigate and play the six rollouts and five feedback clips from the offline ZIP."""

import tempfile
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

from tools.five_browser_smoke import ELEMENT, firefox
from tools.package_repeated_five import Links
from tools.paint_rollout_report import LAYOUTS, OUT, STAGES

PLAY = """
const v=arguments[0], finish=arguments[arguments.length-1];
if (!v || !v.src.startsWith('file:')) return finish(false);
const timeout=setTimeout(()=>finish(false),12000);
v.muted=true;
v.addEventListener('timeupdate',()=>{
  if(v.currentTime>0.1 && v.videoWidth===960){clearTimeout(timeout);v.pause();finish(true);}
});
v.play().catch(()=>{clearTimeout(timeout);finish(false)});
"""


def check():
    # The desktop Firefox has a private /tmp. Put the extracted report where both processes see it.
    with tempfile.TemporaryDirectory(prefix="paint-report-", dir=OUT.parent.resolve()) as td:
        root = Path(td)
        with ZipFile(OUT.with_suffix(".zip")) as z:
            z.extractall(root)
        for page in root.glob("*.html"):
            p = Links()
            p.feed(page.read_text())
            for raw in p.urls:
                url = urlsplit(raw)
                if url.scheme or url.netloc:
                    raise ValueError(f"External link in offline report: {raw}")
                if url.path and not (page.parent / unquote(url.path)).is_file():
                    raise FileNotFoundError(raw)
        with firefox(root) as wd:
            wd("POST", "/timeouts", {"implicit": 4000, "script": 20000})

            def element(css):
                return wd("POST", "/element", {"using": "css selector", "value": css})

            def click(css):
                wd("POST", f"/element/{element(css)[ELEMENT]}/click", {})

            wd("POST", "/url", {"url": (root / "index.html").as_uri()})
            for layout in LAYOUTS:
                click(f'nav a[href="#layout-{layout}"]')
                click(f'button[data-group="clips-{layout}"]')
                advanced = wd(
                    "POST",
                    "/execute/async",
                    {
                        "script": """
                const group=document.getElementById(arguments[0]), done=arguments[arguments.length-1];
                let i=0;
                const timer=setInterval(()=>{
                  const vs=[...group.querySelectorAll('video')];
                  if(vs.every(v=>v.currentTime>.1 && !v.paused)){
                    clearInterval(timer);done(true);
                  }else if(++i>150){clearInterval(timer);done(false);}
                },80);
                """,
                        "args": [f"clips-{layout}"],
                    },
                )
                if not advanced:
                    raise ValueError(f"Group playback failed on layout {layout}")
                click(f'button[data-group="clips-{layout}"]')
                for slug in ("no-note", "book-note", "after-seeds"):
                    page = f"layout-{layout.lower()}-{slug}.html"
                    click(f'a[href="{page}"]')
                    if not wd(
                        "POST", "/execute/async", {"script": PLAY, "args": [element("video")]}
                    ):
                        raise ValueError(f"Video failed at {page}")
                    click(f'a[href="index.html#layout-{layout}"]')
            wd("POST", "/url", {"url": (root / "notes.html").as_uri()})
            for i, (_, note, *_) in enumerate(STAGES, 1):
                q = wd("GET", f"/element/{element(f'#note-{i} blockquote')[ELEMENT]}/text")
                if q != note.read_text().strip():
                    raise ValueError(f"Inexact note at stage {i}")
                click(f"#note-{i} summary")
                if not wd(
                    "POST",
                    "/execute/async",
                    {"script": PLAY, "args": [element(f"#note-{i} video")]},
                ):
                    raise ValueError(f"Could not play feedback {i}")
    print(
        "Offline browser verified: 6 trial pages, 2 simultaneous comparisons, 5 verbatim notes and feedback films."
    )


if __name__ == "__main__":
    check()
