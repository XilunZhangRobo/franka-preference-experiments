"""Verify independent clip playback from a freshly extracted offline study report."""

import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

from tools.five_browser_smoke import ELEMENT, firefox
from tools.ordering_curriculum_report import ROOT, TASKS


def check():
    archive = ROOT.with_name("ordering-curriculum-report.zip")
    played = {}
    with tempfile.TemporaryDirectory(prefix="ordering-browser-", dir=ROOT.parent) as temporary:
        work = Path(temporary).resolve()
        with ZipFile(archive) as reader:
            if any(not (work / p).resolve().is_relative_to(work) for p in reader.namelist()):
                raise ValueError("Archive member outside the test folder")
            reader.extractall(work)
        with firefox(work) as wd:
            wd("POST", "/timeouts", {"implicit": 5000, "script": 20000})

            def click(selector):
                element = wd("POST", "/element", {"using": "css selector", "value": selector})[
                    ELEMENT
                ]
                wd("POST", f"/element/{element}/click", {})

            wd("POST", "/url", {"url": (work / "Open report.html").as_uri()})
            for task in TASKS:
                click(f'nav a[href="#{task}"]')
                phase = "final-note" if task == "05-shared" else "encounter"
                page = f"{task}-{phase}.html"
                wd(
                    "POST",
                    "/execute/sync",
                    {
                        "script": "document.querySelector(arguments[0]).closest('details').open=true;",
                        "args": [f'a[href="{page}"]'],
                    },
                )
                click(f'a[href="{page}"]')
                if wd("GET", "/url") != (work / ROOT / page).as_uri():
                    raise ValueError(f"Navigation did not open {page}")
                result = wd(
                    "POST",
                    "/execute/async",
                    {
                        "script": """
                  const resolve=arguments[arguments.length-1], v=document.querySelector('video');
                  if (!v || !v.src.startsWith('file:')) return resolve({error:'missing local clip'});
                  const stop=setTimeout(()=>resolve({error:v.error?.message || 'timeout'}),15000);
                  v.muted=true;
                  v.addEventListener('timeupdate',()=>{if(v.currentTime>.1&&v.videoWidth){
                    clearTimeout(stop);v.pause();resolve({width:v.videoWidth,advanced:v.currentTime});}});
                  v.play().catch(e=>{clearTimeout(stop);resolve({error:e.message})});
                """,
                        "args": [],
                    },
                )
                if "error" in result:
                    raise ValueError((task, result))
                played[task] = result
                click(f'a[href="index.html#{task}"]')
    print(json.dumps(played, indent=2))


if __name__ == "__main__":
    check()
