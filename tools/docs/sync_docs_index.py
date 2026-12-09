#!/usr/bin/env python3
"""Sync docs/project-overview.md from README.md.

README.md is the source of truth for the project overview. This script mirrors
it into the project overview with site link adjustments and skips README-only lines.
"""

from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
DOCS_INDEX = ROOT / "docs/project-overview.md"


def sync_docs_index() -> None:
    text = README.read_text(encoding="utf-8")
    text = re.sub(r"(?m)^[ \t]*<!-- readme-only -->[^\n]*\n", "", text)
    text = text.replace("](./docs/", "](./")
    text = re.sub(r"""(<a\s+href=["']\./[^"'#?]+)\.md(?=[#?"'])""", r"\1.html", text)
    text = text.replace(
        "](./project_test_scripts.md)",
        "](./maintenance.md#%E6%B5%8B%E8%AF%95%E8%84%9A%E6%9C%AC%E7%B4%A2%E5%BC%95)",
    )
    DOCS_INDEX.write_text(text, encoding="utf-8")
    print(f"Synced {DOCS_INDEX.relative_to(ROOT)} from {README.relative_to(ROOT)}")


def main() -> int:
    sync_docs_index()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
