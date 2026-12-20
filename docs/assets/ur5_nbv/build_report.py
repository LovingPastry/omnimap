#!/usr/bin/env python3
"""Build the offline report from a Markdown title and HTML sections.

Run from any directory: python3 docs/assets/ur5_nbv/build_report.py
Edit the Markdown and dashboard.html, then rebuild; never edit generated HTML.
"""

import base64
import hashlib
import mimetypes
import re
from datetime import datetime, timezone
from html import escape
from pathlib import Path


def main():
    assets = Path(__file__).resolve().parent
    root = assets.parents[2]
    source = root / "docs/ur5_nbv_kinematics_report.md"
    output = source.with_suffix(".html")
    template = (assets / "dashboard.html").read_bytes()
    original = source.read_bytes()
    heading, _, sections = original.decode("utf-8").partition("\n")
    if not heading.startswith("# ") or not sections.lstrip().startswith("<"):
        raise ValueError("Expected a Markdown title followed by HTML sections")
    title = heading[2:].strip()
    anchor = re.sub(r"[^\w-]", "", title)
    digest = hashlib.sha256(original).hexdigest()
    fields = {
        "LANG": "zh-CN",
        "TITLE": "UR5 × 主动视觉｜从信息收益到可执行视角",
        "SOURCE_PATH": source.relative_to(root).as_posix(),
        "SOURCE_SHA256": digest,
        "SOURCE_SHA256_SHORT": digest[:12],
        "TEMPLATE_SHA256": hashlib.sha256(template).hexdigest(),
        "GENERATED_AT": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "BODY_HTML": f'<h1 id="{anchor}">{escape(title)}</h1>\n{sections.strip()}',
    }
    page = re.sub(r"\{\{([A-Z_0-9]+)\}\}", lambda m: fields[m[1]], template.decode("utf-8"))

    def embed(match):
        relative = match.group(1)
        image = (source.parent / relative).resolve()
        if image.parent != assets:
            raise ValueError(f"Unexpected image path: {relative}")
        mime = mimetypes.guess_type(image.name)[0]
        encoded = base64.b64encode(image.read_bytes()).decode("ascii")
        return f'src="data:{mime};base64,{encoded}"'
    page = re.sub(r'src="(assets/ur5_nbv/[^"<>]+)"', embed, page)
    output.write_text(page, encoding="utf-8")
    print(f"Offline report: {output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
