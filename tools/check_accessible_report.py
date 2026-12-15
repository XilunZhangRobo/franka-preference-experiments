"""Verify every inline Cycles film in the extracted five-family report offline."""

import argparse
import json
import subprocess
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

import imageio_ffmpeg

if __package__:
    from .accessible_films import load, validate_film, verify_decoding
    from .five_browser_smoke import firefox
else:
    from accessible_films import load, validate_film, verify_decoding
    from five_browser_smoke import firefox

FAMILIES = {"shelf", "fabric", "game", "coffee", "jars"}


class References(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs = []
        self.players = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        self.refs.extend(v for k, v in attrs if k in {"href", "src", "poster"} and v)
        if tag == "source":
            raise ValueError("Each inline player requires one explicit, verifiable film")
        if tag == "video":
            if not values.get("src") or not values.get("poster"):
                raise ValueError("Review player requires a film and matching poster")
            self.players.append((values["src"], values["poster"]))


def resolve(root, page, ref):
    url = urlsplit(ref)
    target = (page.parent / unquote(url.path)).resolve() if url.path else page
    if url.scheme or url.netloc or not target.is_relative_to(root) or not target.is_file():
        raise ValueError(f"{page.name} contains a nonportable reference {ref!r}")
    return target


def portable_files(report):
    root = report.resolve()
    source_index = root / "film-sources.json"
    sources = load(source_index)
    files = {source_index}
    pages = set()
    pending = [root / "index.html"]
    hosts = {}
    inline_pages = {}
    while pending:
        page = pending.pop()
        if page in pages:
            continue
        pages.add(page)
        files.add(page)
        parser = References()
        parser.feed(page.read_text())
        for ref in parser.refs:
            target = resolve(root, page, ref)
            files.add(target)
            if target.suffix == ".html":
                pending.append(target)
        if page.stem in FAMILIES and not parser.players:
            raise ValueError(f"{page.name}: missing family overview film")
        if page.stem not in FAMILIES | {"index"} and (
            not parser.players
            or resolve(root, page, parser.players[0][0])
            != root / "films" / page.stem / "review.mp4"
        ):
            raise ValueError(f"{page.name}: the first player must show this trial")
        for ref, poster in parser.players:
            target = resolve(root, page, ref)
            slug = target.parent.name
            if (
                slug not in sources
                or target != root / "films" / slug / "review.mp4"
                or resolve(root, page, poster) != target.with_name("start.jpg")
            ):
                raise ValueError(f"{page.name}: unexpected inline player {ref}")
            if page.stem in FAMILIES and not (
                slug.startswith(page.stem + "-")
                or (page.stem == "fabric" and slug == "label-covers")
            ):
                raise ValueError(f"{page.name}: review film belongs to a different family")
            inline_pages.setdefault(slug, set()).add(page)
            hosts.setdefault(slug, page)
    if not {root / f"{f}.html" for f in FAMILIES} <= pages or set(hosts) != set(sources):
        raise ValueError("Film coverage or primary family pages are incomplete")
    for slug, entry in sources.items():
        canonical = resolve(root, source_index, entry["page"])
        if canonical not in inline_pages[slug]:
            raise ValueError(f"{slug}: missing inline player on its trial page")
        hosts[slug] = canonical
        source = resolve(root, source_index, entry["poses"])
        folder = root / "films" / slug
        meta = validate_film(folder, source, entry["interval"])
        if source.stem != meta["source_archive_sha256"]:
            raise ValueError(f"{slug}: incorrect portable pose archive")
        files.update([source, folder / "render.json", folder / "end.jpg"])
    return files, pages, hosts


def decode_all(movie, meta):
    result = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-xerror",
            "-nostdin",
            "-progress",
            "pipe:1",
            "-i",
            str(movie),
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    counts = [
        int(line.split("=", 1)[1])
        for line in result.stdout.splitlines()
        if line.startswith("frame=")
    ]
    if not counts or counts[-1] != len(meta["frame_times"]):
        raise ValueError(f"{movie}: incomplete frame decode")


def inspect(archive, temporary):
    root = (temporary / "extracted").resolve()
    with ZipFile(archive) as zipped:
        if zipped.testzip():
            raise ValueError("ZIP checksum failure")
        if len(zipped.namelist()) != len(set(zipped.namelist())):
            raise ValueError("Duplicate ZIP member")
        for name in zipped.namelist():
            if not (root / name).resolve().is_relative_to(root):
                raise ValueError(f"Unsafe ZIP member {name!r}")
        zipped.extractall(root)
    files, pages, hosts = portable_files(root)
    if files != set(p for p in root.rglob("*") if p.is_file()):
        raise ValueError("Unexpected or unreachable files in the published edition")
    movies = {}
    with firefox(temporary) as browser:
        for page in sorted(set(hosts.values())):
            browser("POST", "/url", {"url": page.as_uri()})
            wanted = [slug for slug, host in hosts.items() if host == page]
            result = browser(
                "POST",
                "/execute/async",
                {
                    "args": [wanted],
                    "script": """
                const wanted = arguments[0], done = arguments[arguments.length-1];
                (async () => {
                  const results={};
                  for(const v of document.querySelectorAll('video')){
                    const slug=new URL(v.src).pathname.split('/').at(-2);
                    if(!wanted.includes(slug) || results[slug]) continue;
                    v.muted=true;
                    const deadline=Date.now()+8000;
                    await v.play();
                    while(!v.ended && v.currentTime<.08 && Date.now()<deadline)
                      await new Promise(r=>setTimeout(r,20));
                    if(!(v.currentTime>0) || v.error) throw Error('Playback did not advance: '+slug);
                    if(v.duration>.4) v.currentTime=v.duration-.25;
                    while(!v.ended && Date.now()<deadline) await new Promise(r=>setTimeout(r,25));
                    if(!v.ended || v.error) throw Error('Playback did not finish: '+slug);
                    results[slug]=[v.videoWidth,v.videoHeight,v.duration];
                  }
                  done({results});
                })().catch(e=>done({error:String(e)}));""",
                },
            )
            if "error" in result:
                raise ValueError(result["error"])
            if set(result["results"]) != set(wanted):
                raise ValueError("Browser skipped a requested film")
            for slug, dimensions in result["results"].items():
                folder = root / "films" / slug
                meta = load(folder / "render.json")
                verify_decoding(meta, *dimensions)
                decode_all(folder / "review.mp4", meta)
                movies[slug] = dict(
                    size=dimensions[:2],
                    duration=dimensions[2],
                    source_seconds=[meta["source_start_seconds"], meta["source_end_seconds"]],
                    speed=meta["playback_speed"],
                )
    if set(movies) != set(hosts):
        raise ValueError("Missing offline playback")
    return dict(pages=len(pages), cycles_films=len(movies), offline_playback=movies)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(
        prefix="playback-check-", dir=args.archive.resolve().parent
    ) as scratch:
        print(json.dumps(inspect(args.archive, Path(scratch)), indent=2))
