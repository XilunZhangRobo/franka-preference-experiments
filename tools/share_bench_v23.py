"""Package Gemini's existing rollout viewer for static GitHub Pages hosting."""

import hashlib
from html import escape
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import subprocess

import imageio_ffmpeg
from PIL import Image

SOURCE = Path("runs/bench-v2/viewer/index.html")
OUT = Path("reports/benchmark-v23")


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs = []
        self.cards = 0
        self.videos = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("class") == "card":
            self.cards += 1
        if tag == "video":
            self.videos += 1
        for attr in ("src", "href", "poster"):
            if attr in attrs:
                self.refs.append(attrs[attr])


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "media").mkdir(exist_ok=True)
    text = SOURCE.read_text()
    provenance = dict(source_report=str(SOURCE),
                      source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                      adaptations=["relative media URLs", "site navigation", "responsive layout",
                                   "6x playback for videos longer than 20 seconds",
                                   "decision-explanation provenance", "experiment filter"],
                      files={})

    def copy_asset(match):
        attr, value = match.groups()
        source = (SOURCE.parent / value).resolve()
        if not source.is_relative_to(Path("runs/bench-v2").resolve()) or not source.is_file():
            raise ValueError(f"Unresolved or external asset: {value}")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        dest = Path("media") / (digest + source.suffix)
        shutil.copyfile(source, OUT / dest)
        provenance["files"][str(source.relative_to(Path.cwd()))] = dict(
            file=str(dest), sha256=digest, bytes=source.stat().st_size)
        return f'{attr}="{dest}"'

    text = re.sub(r'\b(src|href|poster)="([^"]+)"', copy_asset, text)
    text = text.replace('<html><head>', '<html lang="en"><head><meta name="viewport" content="width=device-width,initial-scale=1">')
    text = text.replace('<body>', '<body><nav class="site-nav"><a href="../">Franka experiments</a>'
                        '<a href="../personalization-evidence/">Earlier personalization report</a>'
                        '<a href="#cards">Trial recordings</a>'
                        '<a href="summary.md">Full summary</a></nav>', 1)
    text = text.replace('Astra Reasoning Trace (', 'Model-reported decision explanation (')
    text = text.replace('MP4 not rendered yet (trajectory.npz saved — run <code>bench_v2 render-video</code>).',
                        'Frame strip available. A video has not been rendered for this trial.')
    text = text.replace('preload="metadata"', 'playsinline preload="none"')
    def video_preview(match):
        tag = match.group(0)
        filename = re.search(r'src="([^"]+)"', tag).group(1)
        video = OUT / filename
        preview = video.with_suffix(".poster.jpg")
        if not preview.exists():
            subprocess.run(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                 "-y", "-ss", "0.5", "-i", str(video), "-frames:v", "1",
                 "-vf", "scale=960:-2", "-threads", "1", str(preview)],
                check=True,
            )
        with Image.open(preview) as image:
            width, height = image.size
        provenance.setdefault("video_previews", {})[filename] = dict(
            file=str(preview.relative_to(OUT)), source_time_s=0.5,
            width=width, height=height)
        return tag.replace("<video ", f'<video poster="{preview.relative_to(OUT)}" width="{width}" height="{height}" ')

    text = re.sub(r'<video\b[^>]*>', video_preview, text)
    text = text.replace('</head>', '<script defer src="player.js"></script></head>', 1)
    for old, new in (('>empty</option>', '>No history</option>'),
                     ('>replay</option>', '>Direct visual replay</option>'),
                     ('>ordinary</option>', '>Ordinary note</option>'),
                     ('>structured</option>', '>Structured note</option>'),
                     ('>axis1</option>', '>1 · Laterality and orientation</option>'),
                     ('>axis2</option>', '>2 · Clearance and motion style</option>'),
                     ('>axis3</option>', '>3 · Organization</option>'),
                     ('>axis4</option>', '>4 · Initiative and checkpoints</option>'),
                     ('>axis5</option>', '>5 · Protection under scarcity</option>'),
                     ('>comp_1x2</option>', '>Combined axes 1 and 2</option>')):
        text = text.replace(old, new)
    # Keep experiment names as data identifiers while adding a visible selection.
    experiments = sorted(set(re.findall(r'data-exp="([^"]+)"', text)))
    labels = {
        "cold_gate_v23": "Cold start · initial",
        "cold_gate_v23_strict_scope": "Cold start · strict scope",
        "transfer_pilot_v23": "Transfer · initial",
        "transfer_pilot_v23_strict_scope": "Transfer · strict scope",
    }
    options = ''.join(f'<option value="{escape(exp)}">{escape(labels.get(exp, exp))}</option>'
                      for exp in experiments)
    text = text.replace('<div class="controls">', '<div class="controls">'
                        '<label>Experiment: <select id="fExperiment" onchange="applyFilters()">'
                        '<option value="">All</option>' + options + '</select></label>', 1)
    text = text.replace("  let shown=0;", "  const exp=document.getElementById('fExperiment').value;\n  let shown=0;")
    text = text.replace("const vis=(!m||el.dataset.method===m)",
                        "const vis=(!exp||el.dataset.exp===exp)&&(!m||el.dataset.method===m)")
    scan = Links()
    scan.feed(text)
    notice = (
        f'<p class="publication-note">This report contains {scan.cards} evaluated trial views, '
        f'{scan.cards} frame strips and {scan.videos} rendered videos. '
        'Decision explanation panels reproduce model-reported justifications from the saved outputs. '
        'Use the filters to select the experiment, method, preference axis and outcome.</p>'
    )
    text = text.replace('<details style="margin:12px 0;">', notice + '<details style="margin:12px 0;">', 1)
    css = """
.site-nav{display:flex;flex-wrap:wrap;gap:12px 24px;margin:0 0 22px;padding:0 0 14px;border-bottom:1px solid #3a4250}
a{color:#91bfff;text-underline-offset:3px}.publication-note{max-width:100ch;font-size:14px;line-height:1.6;color:#c2cad6}
.grid{grid-template-columns:repeat(auto-fill,minmax(min(100%,560px),1fr))}
.card{min-width:0}.hdr{flex-wrap:wrap}.hdr b{overflow-wrap:anywhere}
label.play{display:block;font-size:13px;margin:8px 0}
.controls select{max-width:100%}video{background:#0f1216;aspect-ratio:auto;height:auto;object-fit:contain}
@media(max-width:620px){body{padding:14px}.grid{grid-template-columns:1fr}.controls label{display:flex;flex-direction:column;max-width:100%}}
"""
    text = text.replace('</style>', css + '</style>', 1)
    (OUT / "index.html").write_text(text)
    shutil.copyfile("tools/preference_report_assets/player.js", OUT / "player.js")
    for name in ("summary.md", "report.json"):
        shutil.copyfile(Path("runs/bench-v2") / name, OUT / name)
    provenance["trial_views"] = scan.cards
    provenance["rendered_videos"] = scan.videos
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    check = Links()
    check.feed((OUT / "index.html").read_text())
    for value in check.refs:
        if value.startswith(("../", "#")):
            continue
        assert (OUT / value).is_file(), value
    for item in provenance["files"].values():
        assert hashlib.sha256((OUT / item["file"]).read_bytes()).hexdigest() == item["sha256"]
    assert scan.cards == 384 and scan.videos == 28
    print(json.dumps(dict(trials=scan.cards, videos=scan.videos,
                          media_files=len(provenance["files"]),
                          bytes=sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()))))


if __name__ == "__main__":
    main()
