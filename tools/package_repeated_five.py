"""Package the local report and its linked evidence for offline review."""

import os
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from tools.repeated_five_report import ROOT


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        self.urls.extend(value for key, value in attrs if key in ("href", "src") and value)


def linked_files():
    checkout = Path.cwd().resolve()
    todo = [
        ROOT / name
        for name in ("index.html", "paired-results.json", "evidence-check.json", "README.md")
    ]
    files = set()
    while todo:
        path = Path(os.path.normpath(todo.pop()))
        if path in files:
            continue
        if not path.resolve().is_relative_to(checkout) or not path.is_file():
            raise ValueError(f"Broken or external artifact path: {path}")
        files.add(path)
        if path.suffix == ".html":
            parser = Links()
            parser.feed(path.read_text())
            urls = parser.urls
        elif path.suffix == ".md":
            urls = re.findall(r"\]\(([^)\s]+)\)", path.read_text())
        else:
            continue
        for url in urls:
            parts = urlsplit(url)
            if not parts.scheme and not parts.netloc and parts.path:
                todo.append(path.parent / unquote(parts.path))
    return files


def main():
    target = ROOT.with_name("repeated-five-report.zip")
    files = linked_files()
    temporary = target.with_suffix(".part")
    with ZipFile(temporary, "w") as archive:
        archive.writestr(
            "Open report.html",
            '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=runs/repeated-five-v1/index.html"><a href="runs/repeated-five-v1/index.html">Open the experiment report</a>',
        )
        for path in sorted(files):
            media = path.suffix.lower() in {".jpg", ".jpeg", ".mp4", ".png"}
            archive.write(path, str(path), compress_type=ZIP_STORED if media else ZIP_DEFLATED)
    with ZipFile(temporary) as archive:
        if broken := archive.testzip():
            raise ValueError(f"Unreadable file in report archive: {broken}")
    temporary.replace(target)
    print(f"{target} includes {len(files)} checked artifacts.")


if __name__ == "__main__":
    main()
