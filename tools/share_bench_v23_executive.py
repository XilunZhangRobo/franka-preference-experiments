"""Package the visual executive report and its immutable evidence for GitHub Pages.

Run with ``.venv/bin/python -m tools.share_bench_v23_executive``.
The earlier full viewer remains accessible as archive.html.
"""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import imageio_ffmpeg

from tools import bench_v2_report as report
from tools import share_bench_v23 as archive


def main():
    archive.main()
    out = archive.OUT
    shutil.copyfile(out / "index.html", out / "archive.html")
    source = report.build_executive_report()
    text = source.read_text()
    trials = report._load_canonical_trials(source.parent)
    assets = {}
    for trial in trials:
        for key in ("mp4", "strip"):
            ref = trial[key]
            if not ref:
                continue
            original = (source.parent / ref).resolve()
            if not original.is_file() or not original.is_relative_to(report.ROOT.resolve()):
                raise ValueError(f"Unresolved report asset: {ref}")
            digest = hashlib.sha256(original.read_bytes()).hexdigest()
            target = Path("media") / (digest + original.suffix)
            shutil.copyfile(original, out / target)
            assets[ref] = dict(file=str(target), sha256=digest,
                               bytes=original.stat().st_size)
    for ref, asset in sorted(assets.items(), key=lambda item: -len(item[0])):
        text = text.replace(ref, asset["file"])
        for trial in trials:
            for key in ("mp4", "strip"):
                if trial[key] == ref:
                    trial[key] = asset["file"]

    nav = ('<div class="publication-nav"><a href="../">Franka experiments</a>'
           '<a href="../personalization-evidence/">Earlier personalization study</a>'
           '<a href="archive.html">Earlier full viewer (384 trials)</a>'
           '<a href="trials.json">Trial data</a></div>')
    note_links = []
    (out / "notes").mkdir(exist_ok=True)
    for persona in ("P_AA", "P_AB", "P_BA", "P_BB"):
        for method in ("ordinary", "structured"):
            original = report.ROOT / "writers" / "transfer_pilot_writers_v23" / persona / method / "note.md"
            filename = f"{persona}-{method}.md"
            shutil.copyfile(original, out / "notes" / filename)
            note_links.append(f'<a href="notes/{filename}">{persona} · {method}</a>')
    notice = ('<aside class="publication-notice"><strong>Reading this report.</strong> '
              'This view selects 304 trials from v2.3 transfer tests and tightened scope controls. '
              'The earlier 384-trial viewer also includes superseded scope tests. '
              'The 25 available videos appear beside their comparisons and in the explorer; '
              'every trial has a storyboard. Videos longer than 20 seconds start at 6×, '
              'with adjustable playback speed. '
              '<details><summary>Full saved writer notes</summary><div class="note-links">'
              + ''.join(note_links) + '</div></details></aside>')
    text = text.replace('<main class="wrap">', '<main class="wrap">' + nav + notice, 1)
    text = text.replace('preload="metadata"', 'preload="none"')
    text = text.replace('Speed: 1×</button>', 'Speed: auto</button>')
    text = text.replace('raw reasoning traces', 'saved decision explanations')
    text = text.replace('lossless 25 Hz', '25 Hz')
    text = text.replace('verified simulation logs', 'saved simulation logs')
    # Poster frames are extracted by the archive packager from these same videos.
    import re
    def add_poster(match):
        tag = match if isinstance(match, str) else match.group(0)
        path = re.search(r'src="([^"#]+)', tag).group(1)
        if path.startswith('${'):
            return tag
        poster = Path(path).with_suffix('.poster.jpg')
        if not (out / poster).is_file():
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error',
                            '-y', '-ss', '0.5', '-i', str(out / path), '-frames:v', '1',
                            '-vf', 'scale=960:-2', '-threads', '1', str(out / poster)], check=True)
        return tag.replace('<video ', f'<video poster="{poster}" ')
    text = re.sub(r'<video\b[^>]+>', add_poster, text)
    for trial in trials:
        if trial['mp4']:
            add_poster(f'<video src="{trial["mp4"]}">')
    # Modal videos are created dynamically and use the same poster convention.
    text = text.replace('controls autoplay loop muted playsinline src="${esc(t.mp4)}"',
                        'controls autoplay loop muted playsinline poster="${esc(t.mp4.replace(/\\.mp4$/, ".poster.jpg"))}" src="${esc(t.mp4)}"')
    text = text.replace('</head>', '<script defer src="executive-player.js"></script></head>', 1)
    css = """
.publication-nav,.note-links{display:flex;gap:12px 24px;flex-wrap:wrap;margin:0 0 18px}
.publication-nav a,.note-links a{color:#0f766e;text-underline-offset:3px}
.publication-notice{background:#fff;border:1px solid #e6e3da;padding:16px 20px;border-radius:12px;margin-bottom:28px;font-size:14px;line-height:1.6}
.publication-notice details{margin-top:10px}.note-links{margin-top:12px}
.play{display:block;font-size:12px;margin:6px 0 12px}.play select{padding:4px 8px;border:1px solid #d2d5dc;border-radius:5px}
.vcard{min-width:0}.vsub,.note-quote{overflow-wrap:anywhere}section{scroll-margin-top:110px}
.modal{width:min(1050px,96vw);box-sizing:border-box}.modal pre{white-space:pre-wrap;overflow-wrap:anywhere}
@media(max-width:620px){.topnav-inner{flex-wrap:wrap}.brand{white-space:normal}.nav-links{flex-wrap:wrap}.two-col,.chart-grid,.kpi-grid,.audit-grid{grid-template-columns:1fr}.panel-hdr{flex-wrap:wrap}.sync-bar{flex-wrap:wrap}.filter-bar select{max-width:100%}.wrap{padding-left:14px;padding-right:14px}.publication-notice{padding:14px}.modal{padding:14px}.table-card{overflow-x:auto}}
"""
    text = text.replace('</style>', css + '</style>', 1)
    (out / "index.html").write_text(text)
    shutil.copyfile("tools/preference_report_assets/executive-player.js", out / "executive-player.js")
    (out / "trials.json").write_text(json.dumps(trials, ensure_ascii=False, indent=2) + '\n')
    provenance = dict(source_report=str(source.resolve().relative_to(Path.cwd())),
                      source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      trial_count=len(trials), videos=sum(bool(t['mp4']) for t in trials),
                      assets=assets, archive='archive.html',
                      adaptations=['portable media links', '6x long-video playback',
                                   'responsive layout', 'full writer notes',
                                   'report scope and explanation provenance'])
    (out / "executive-provenance.json").write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(dict(report=str(out / 'index.html'), trials=len(trials),
                          videos=provenance['videos'], assets=len(assets))))


if __name__ == '__main__':
    main()
