"""Add a paper to the reading list in one step.

    python scripts/add_paper.py 2412.14492                 # an arXiv id
    python scripts/add_paper.py https://arxiv.org/abs/2412.14492
    python scripts/add_paper.py https://example.org/paper  # any page with citation_* meta tags
    python scripts/add_paper.py 2412.14492 --plant tep --id faultexplainer

Writes knowledge/corpus/<id>.md with the front-matter header filled in (id,
title, authors, year, url, license, kind, plant) and the abstract as published.
The next investigation picks it up; there is nothing else to register.

Only the abstract is stored. To make the paper useful for a specific fault, add
short excerpts by hand under "## Excerpt: ..." headings, copied word for word
from the paper: a hypothesis may only quote what is really there, and the
quote checker compares against this file. Store full text only if the license
allows redistribution (CC BY, CC0, public domain), and keep the license line
accurate either way.
"""

from __future__ import annotations

import argparse
import html
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "faultlab" / "knowledge" / "corpus"
USER_AGENT = "faultlab-add-paper/1.0"

_ARXIV_ID = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")
_LICENSES = {
    "creativecommons.org/licenses/by/4.0": "CC BY 4.0",
    "creativecommons.org/licenses/by-sa/4.0": "CC BY-SA 4.0",
    "creativecommons.org/licenses/by-nc-sa/4.0": "CC BY-NC-SA 4.0",
    "creativecommons.org/licenses/by-nc-nd/4.0": "CC BY-NC-ND 4.0",
    "creativecommons.org/publicdomain/zero/1.0": "CC0 1.0",
    "arxiv.org/licenses/nonexclusive-distrib/1.0": "arXiv non-exclusive distribution license 1.0",
}


def resolve(source: str) -> tuple[str, str | None]:
    """The page to read, and the arXiv id if it is an arXiv paper."""
    m = _ARXIV_ID.search(source)
    if m and ("arxiv" in source.lower() or source.strip().startswith(m.group(0))):
        return f"https://arxiv.org/abs/{m.group(1)}", m.group(1)
    if not source.startswith(("http://", "https://")):
        raise SystemExit(f"not an arXiv id or a URL: {source!r}")
    return source, None


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf-8", errors="replace")


def parse_page(page: str) -> dict:
    """Title, authors, year, abstract and license from citation/Dublin Core/OG meta tags."""
    def meta(*names: str) -> list[str]:
        out = []
        for name in names:
            pattern = r'<meta\s+(?:name|property)="%s"\s+content="([^"]*)"' % re.escape(name)
            out += [html.unescape(v).strip() for v in re.findall(pattern, page, re.I)]
        return [v for v in out if v]

    authors = meta("citation_author", "dc.creator", "DC.creator")
    # citation_author is usually "Surname, Given"; show it the way people read it.
    authors = [" ".join(reversed(a.split(", ", 1))) if ", " in a else a for a in authors]
    date = (meta("citation_date", "citation_publication_date", "dc.date") or [""])[0]
    abstract = (meta("citation_abstract", "dc.description", "description", "og:description") or [""])[0]

    license_ = "unknown: check before storing more than the abstract"
    for href in re.findall(r'href="([^"]+)"', page):
        for key, name in _LICENSES.items():
            if key in href:
                license_ = name
                break
        else:
            continue
        break

    return {
        "title": (meta("citation_title", "dc.title", "og:title") or [""])[0],
        "authors": ", ".join(authors),
        "year": (re.search(r"(19|20)\d\d", date) or [""])[0] if date else "",
        "abstract": " ".join(abstract.split()),
        "license": license_,
    }


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48] or "paper"


def render(info: dict, *, doc_id: str, url: str, plant: str, kind: str) -> str:
    header = {
        "id": doc_id, "title": info["title"], "authors": info["authors"], "year": info["year"],
        "url": url, "license": info["license"], "kind": kind, "plant": plant,
        "content": "abstract only (added by scripts/add_paper.py)",
    }
    head = "\n".join(f"{k}: {v}" for k, v in header.items())
    return f"---\n{head}\n---\n\n## Abstract\n\n{info['abstract']}\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Add a paper to knowledge/corpus/.")
    ap.add_argument("source", help="arXiv id, arXiv URL, or any URL with citation meta tags")
    ap.add_argument("--plant", default="tep", help="cstr | tep | any (default tep)")
    ap.add_argument("--kind", default="paper", choices=["paper", "manual", "dataset-doc"])
    ap.add_argument("--id", default="", help="document id (default: from the arXiv id or title)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = ap.parse_args()

    url, arxiv_id = resolve(args.source)
    info = parse_page(fetch(url))
    if not info["title"] or not info["abstract"]:
        print(f"Could not find a title and abstract at {url}. Write the file by hand; "
              "see the header format in faultlab/knowledge/corpus.py.", file=sys.stderr)
        return 1

    doc_id = args.id or (f"arxiv-{arxiv_id}" if arxiv_id else slug(info["title"]))
    path = CORPUS / f"{doc_id}.md"
    if path.exists() and not args.force:
        print(f"{path} already exists; pass --force to overwrite.", file=sys.stderr)
        return 1
    path.write_text(render(info, doc_id=doc_id, url=url, plant=args.plant, kind=args.kind),
                    encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}")
    print(f"  {info['title']} ({info['year']})")
    print(f"  license: {info['license']}")
    print("Add verbatim excerpts under '## Excerpt: ...' headings if you want hypotheses to cite them.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
