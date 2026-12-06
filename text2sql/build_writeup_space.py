"""Builds the Hugging Face Space that hosts the writeup: text2sql/WRITEUP.md rendered to one static index.html.

uv run --no-project --with markdown python text2sql/build_writeup_space.py --out /tmp/writeup-space
hf upload <user>/<space> /tmp/writeup-space . --repo-type space
"""

import argparse
import html
from pathlib import Path

import markdown

WRITEUP = Path(__file__).parent / "WRITEUP.md"
SPACE_CARD = """---
title: gpt-oss-20b text-to-SQL with Halo
emoji: 🗄️
colorFrom: indigo
colorTo: green
sdk: static
pinned: false
license: apache-2.0
short_description: Writeup for the White Circle Halo Competition (ft-gpt-oss)
tags:
- white-circle-halo-competition
- text-to-sql
- gpt-oss
---

The writeup of a White Circle Halo Competition submission (track ft-gpt-oss), served as index.html.
"""
STYLE = """
body { max-width: 860px; margin: 2.5rem auto; padding: 0 1.25rem; font: 16px/1.6 system-ui, -apple-system, sans-serif;
       color: #1f2328; background: #fff; }
h1 { font-size: 1.9rem; line-height: 1.25; } h2 { margin-top: 2.2rem; border-bottom: 1px solid #d8dee4; }
table { border-collapse: collapse; margin: 1rem 0; font-size: 0.93rem; display: block; overflow-x: auto; }
th, td { border: 1px solid #d0d7de; padding: 0.4rem 0.7rem; text-align: left; vertical-align: top; }
th { background: #f6f8fa; } code { background: #f2f4f6; padding: 0.1rem 0.3rem; border-radius: 4px; font-size: 0.9em; }
pre { background: #f6f8fa; padding: 0.9rem; border-radius: 6px; overflow-x: auto; } pre code { background: none; padding: 0; }
a { color: #0969da; }
@media (prefers-color-scheme: dark) {
  body { color: #e6edf3; background: #0d1117; } h2 { border-color: #30363d; } th, td { border-color: #30363d; }
  th, pre { background: #161b22; } code { background: #1f242c; } a { color: #4493f8; }
}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    text = WRITEUP.read_text()
    title = text.splitlines()[0].lstrip("# ").strip()
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    page = (
        f'<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">\n<title>{html.escape(title)}</title>\n'
        f"<style>{STYLE}</style>\n</head>\n<body>\n{body}\n</body>\n</html>\n"
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "index.html").write_text(page)
    (args.out / "README.md").write_text(SPACE_CARD)
    print(f"wrote {args.out}/index.html and README.md")  # noqa: T201


if __name__ == "__main__":
    main()
