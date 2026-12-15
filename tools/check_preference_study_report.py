"""Check and play the portable research report from a clean offline extraction."""

import argparse
import csv
import hashlib
import json
import socket
import subprocess
import tempfile
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit
from urllib.request import ProxyHandler, Request, build_opener
from zipfile import ZipFile


class Document(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.refs = []
        self.ids = set()
        self.videos = []
        self.feed(path.read_text())

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.add(a["id"])
        self.refs.extend(a[k] for k in ("href", "src", "poster") if k in a)
        if tag == "video":
            self.videos.append(a["src"])


def walk(root):
    pages = {p.resolve(): Document(p) for p in root.glob("*.html")}
    reachable = set()

    def visit(p):
        if p in reachable:
            return
        reachable.add(p)
        for ref in pages[p].refs:
            parsed = urlsplit(ref)
            assert not parsed.scheme and not parsed.netloc, (p, ref)
            dest = (p.parent / unquote(parsed.path)).resolve() if parsed.path else p
            assert dest.is_relative_to(root) and dest.is_file(), (p, ref)
            if dest in pages:
                if parsed.fragment:
                    assert unquote(parsed.fragment) in pages[dest].ids, (p, ref)
                visit(dest)

    visit(root / "index.html")
    assert reachable == set(pages), set(pages) - reachable
    sources = json.loads((root / "sources.json").read_text())
    for item in set(v["file"] for v in sources.values() if "file" in v):
        file = root / item
        with file.open("rb") as inp:
            assert hashlib.file_digest(inp, "sha256").hexdigest() == file.stem, file
    base = "reports/encounter-transfer"
    with (root / sources[base + "/trials.csv"]["file"]).open() as stream:
        rows = list(csv.DictReader(stream))
    for i, row in enumerate(rows):
        page = pages[root / f"trial-{i:03}.html"]
        expected = sources[row["folder"] + "/execution.mp4"]["file"]
        assert len(page.videos) == int(row["n_visits"]) + 1 and page.videos[-1] == expected, (
            i,
            expected,
            page.videos,
        )
        expected_input = sources[row["folder"] + "/controller/input.json"]["file"]
        assert expected_input in page.refs
    return dict(
        pages=len(pages),
        preference_trials=len(rows),
        unique_video_files=len({x for p in pages.values() for x in p.videos}),
    )


def playback(root, scratch):
    browser = build_opener(ProxyHandler({}))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"

    def send(method, path, body=None):
        req = Request(
            endpoint + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        try:
            return json.load(browser.open(req, timeout=30))["value"]
        except HTTPError as exc:
            raise RuntimeError(exc.read().decode()[:700]) from exc

    profiles = scratch / "profiles"
    profiles.mkdir()
    with (scratch / "driver.log").open("w") as log:
        driver = subprocess.Popen(
            [
                "geckodriver",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--profile-root",
                str(profiles),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        session = None
        try:
            for _ in range(100):
                try:
                    send("GET", "/status")
                    break
                except URLError:
                    time.sleep(0.2)
            prefs = {
                "network.proxy.type": 1,
                "network.proxy.http": "127.0.0.1",
                "network.proxy.http_port": 9,
                "network.proxy.ssl": "127.0.0.1",
                "network.proxy.ssl_port": 9,
                "media.autoplay.default": 0,
                "network.connectivity-service.enabled": False,
                "network.captive-portal-service.enabled": False,
            }
            caps = {
                "alwaysMatch": {
                    "browserName": "firefox",
                    "moz:firefoxOptions": {"args": ["-headless"], "prefs": prefs},
                }
            }
            session = "/session/" + send("POST", "/session", {"capabilities": caps})["sessionId"]

            def js(script, *args, wait=False):
                return send(
                    "POST",
                    session + "/execute/" + ("async" if wait else "sync"),
                    {"script": script, "args": list(args)},
                )

            def open_page(name):
                send("POST", session + "/url", {"url": (root / name).as_uri()})

            def follow(selector):
                expected = js("return document.querySelector(arguments[0]).href", selector)
                js("document.querySelector(arguments[0]).click()", selector)
                for _ in range(60):
                    if js("return location.href") == expected:
                        return
                    time.sleep(0.1)
                raise AssertionError((expected, js("return location.href")))

            open_page("index.html")
            follow("a.action")
            follow('#paired a[href^="trial-"]')
            checks = []
            for name in (
                "index.html",
                "packing.html",
                "books.html",
                "material.html",
                "batch.html",
                "surface.html",
                "earlier-first.html",
                "earlier-physical.html",
                "earlier-repeat.html",
                "earlier-scope.html",
                "earlier-contrast.html",
                "earlier-load.html",
                "trial-285.html",
                "trial-537.html",
            ):
                open_page(name)
                count = js("return document.querySelectorAll('video').length")
                assert count, name
                for i in range(count):
                    result = js(
                        """const [i,done]=arguments;const v=document.querySelectorAll('video')[i];v.muted=true;
                        let ended=false;const finish=o=>{if(!ended){ended=true;v.pause();done(o)}};
                        const timer=setTimeout(()=>finish({error:'time out',state:v.readyState}),11000);
                        v.addEventListener('error',()=>finish({error:v.error?.message||'media error'}),{once:true});
                        v.addEventListener('timeupdate',()=>{if(v.currentTime>0 && v.videoWidth>0){
                           clearTimeout(timer);finish({seconds:v.duration,rate:v.playbackRate,review:v.dataset.review==='true'})}});
                        v.play().catch(e=>finish({error:String(e)}));""",
                        i,
                        wait=True,
                    )
                    assert "error" not in result and result["seconds"] > 0, (name, i, result)
                    expected = 6 if result["seconds"] > 20 and not result["review"] else 1
                    assert result["rate"] == expected, (name, i, result)
                    checks.append((name, i))
            return dict(
                browser="Firefox, file URLs, network proxy disabled for external access",
                played=len(checks),
                pages_played=len(set(p for p, _ in checks)),
            )
        finally:
            if session:
                send("DELETE", session)
            driver.terminate()
            driver.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--archive", type=Path, default=Path("reports/personalization-evidence.zip")
    )
    parser.add_argument("--browser", action="store_true")
    opts = parser.parse_args()
    # The Firefox snap can access a visible workspace path even when its /tmp is private.
    with tempfile.TemporaryDirectory(prefix="report-check-", dir=Path.cwd()) as d:
        scratch = Path(d).resolve()
        with ZipFile(opts.archive) as z:
            assert z.testzip() is None
            assert all(
                not Path(n).is_absolute() and ".." not in Path(n).parts for n in z.namelist()
            )
            z.extractall(scratch)
        root = scratch / "personalization-evidence"
        result = walk(root)
        if opts.browser:
            result.update(playback(root, scratch))
        print(json.dumps(result))


if __name__ == "__main__":
    main()
