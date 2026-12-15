"""Exercise a freshly extracted five-family report in a local headless Firefox."""

import argparse
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

ELEMENT = "element-6066-11e4-a52e-4f735466cecf"
FAMILIES = ("photo", "books", "swatches", "labels", "game")


@contextmanager
def firefox(work):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    client = build_opener(ProxyHandler({}))

    def command(method, path, data=None):
        request = Request(
            base + path,
            method=method,
            data=json.dumps(data).encode() if data is not None else None,
            headers={"Content-Type": "application/json"},
        )
        try:
            with client.open(request, timeout=60) as response:
                return json.load(response)["value"]
        except HTTPError as exc:
            raise RuntimeError(exc.read().decode()) from exc

    prefs = {
        "network.proxy.type": 1,
        "network.proxy.http": "127.0.0.1",
        "network.proxy.http_port": 9,
        "network.proxy.ssl": "127.0.0.1",
        "network.proxy.ssl_port": 9,
        "network.dns.disablePrefetch": True,
        "network.prefetch-next": False,
        "app.normandy.enabled": False,
        "datareporting.healthreport.uploadEnabled": False,
        "media.autoplay.default": 0,
        "browser.shell.checkDefaultBrowser": False,
    }
    with (work / "driver.log").open("w+") as log:
        proc = subprocess.Popen(
            [
                "geckodriver",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--marionette-host",
                "127.0.0.1",
                "--profile-root",
                str(work),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        session = None
        try:
            for _ in range(100):
                if proc.poll() is not None:
                    raise RuntimeError("geckodriver exited during startup")
                try:
                    if command("GET", "/status")["ready"]:
                        break
                except URLError:
                    pass
                time.sleep(0.1)
            else:
                raise RuntimeError("geckodriver failed to become ready")
            capabilities = {
                "browserName": "firefox",
                "moz:firefoxOptions": {
                    "args": ["-headless"],
                    "prefs": prefs,
                },
            }
            session = command("POST", "/session", {"capabilities": {"alwaysMatch": capabilities}})[
                "sessionId"
            ]
            yield lambda method, path, data=None: command(
                method, f"/session/{session}" + path, data
            )
        except Exception:
            log.flush()
            log.seek(0)
            print(log.read()[-3000:], file=sys.stderr)
            raise
        finally:
            try:
                if session:
                    command("DELETE", f"/session/{session}")
            finally:
                proc.terminate()
                proc.wait(timeout=10)


def inspect(archive, work):
    root = work / "pages"
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not (root / name).resolve().is_relative_to(root):
                raise ValueError(f"Invalid archive path {name!r}")
        z.extractall(root)
    index = (root / "index.html").as_uri()
    result = {"families": {}, "clips_played": 0, "held_out_sections": 0, "playback": []}
    with firefox(work) as wd:

        def js(script, *args):
            return wd("POST", "/execute/sync", {"script": script, "args": list(args)})

        def click(selector):
            element = wd("POST", "/element", {"using": "css selector", "value": selector})[ELEMENT]
            wd("POST", f"/element/{element}/click", {})

        def check_url(url):
            actual = wd("GET", "/url")
            if actual != url:
                raise RuntimeError(f"Expected {url}, Firefox reached {actual}")

        for family in FAMILIES:
            wd("POST", "/url", {"url": index})
            click(f'a[href="{family}/index.html"]')
            family_url = (root / family / "index.html").as_uri()
            check_url(family_url)
            phases = ["teaching"]
            if js("return !!document.getElementById('transfer')"):
                phases += ["transfer", "exception"]
            result["families"][family] = phases
            for phase in phases:
                click(f'nav a[href$="#{phase}"]')
                check_url(family_url + "#" + phase)
                selector = f'article a[href^="{phase}-"][href$=".html"]'
                trial = js("return document.querySelector(arguments[0]).href", selector)
                click(selector)
                check_url(trial)
                if phase != "teaching":
                    result["held_out_sections"] += 1
                if js("return !!document.querySelector('video')"):
                    playback = wd(
                        "POST",
                        "/execute/async",
                        {
                            "args": [],
                            "script": """
                        const finish = arguments[arguments.length-1];
                        const v = document.querySelector('video');
                        if (!v.currentSrc.startsWith('file:') && !v.src.startsWith('file:')) {
                          finish({error:'nonlocal video'}); return;
                        }
                        v.scrollIntoView({block:"center"});
                        v.muted = true;
                        const start = v.currentTime;
                        const timer = setTimeout(() => finish({error:'playback timeout',
                            readyState:v.readyState, paused:v.paused, ended:v.ended,
                            time:v.currentTime, width:v.videoWidth, duration:v.duration,
                            mediaError:v.error?.message, networkState:v.networkState}), 18000);
                        v.addEventListener('timeupdate', () => {
                          if (v.currentTime > start + .10 && v.videoWidth > 0) {
                            clearTimeout(timer);
                            const measured = {seconds:v.currentTime-start, width:v.videoWidth};
                            v.pause(); finish(measured);
                          }
                        });
                        v.play().catch(e => {clearTimeout(timer); finish({error:String(e)});});
                    """,
                        },
                    )
                    if "error" in playback:
                        raise RuntimeError(f"{trial}: {playback}")
                    result["playback"].append({"family": family, "phase": phase, **playback})
                    result["clips_played"] += 1
                click(f'a[href="index.html#{phase}"]')
                check_url(family_url + "#" + phase)
    if not result["clips_played"] or result["held_out_sections"] < 2:
        raise RuntimeError(f"Missing playable trial or transfer/exception coverage: {result}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--work-root",
        type=Path,
        default=Path.cwd(),
        help="Writable non-hidden directory Firefox snap can read (default: cwd).",
    )
    args = parser.parse_args()
    if not shutil.which("geckodriver"):
        parser.error("geckodriver is required on PATH")
    with tempfile.TemporaryDirectory(prefix="five-browser-", dir=args.work_root.resolve()) as d:
        print(json.dumps(inspect(args.archive.resolve(), Path(d)), indent=2))


if __name__ == "__main__":
    main()
