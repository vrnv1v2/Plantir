"""The reading list: what FaultLab knows before it sees any data.

Every document lives as one file in `knowledge/corpus/` (.md, .txt or .pdf). A
text file starts with a small front-matter header:

    ---
    id: faultexplainer
    title: FaultExplainer: Leveraging Large Language Models for ...
    authors: Khan, Nahar, Chen, Constante Flores, Li
    year: 2024
    url: https://arxiv.org/abs/2412.14492
    license: CC BY-NC-ND 4.0
    kind: paper                # paper | manual | dataset-doc
    plant: tep                 # cstr | tep | any (comma-separated for several)
    ---

A PDF carries the same header in a sidecar file next to it, `<name>.pdf.meta`.
Adding a document is one step: drop the file in the folder and rerun.
`scripts/add_paper.py` writes one from an arXiv id or a URL.

Each document carries an id, and every hypothesis the agent proposes must quote
one of them. A mechanism nobody wrote down is a mechanism the agent cannot cite,
and an uncited hypothesis is rejected before it reaches the belief set.

The corpus also sets each hypothesis's prior (`support`): how strongly the
documents about that mechanism talk about the readings the alarm blamed. That
is what decides which hypothesis is tested first.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parent / "corpus"


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    kind: str          # paper | manual | dataset-doc
    text: str
    authors: str = ""
    year: str = ""
    url: str = ""
    license: str = ""
    plant: str = "any"
    path: str = ""

    def for_plant(self, plant: str | None) -> bool:
        tags = {t.strip() for t in self.plant.split(",")}
        return plant is None or "any" in tags or plant in tags


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Split `---` header lines of `key: value` from the body. No YAML needed."""
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    meta: dict[str, str] = {}
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            return meta, "\n".join(lines[i + 1:])
        key, sep, value = line.partition(":")
        if sep:
            meta[key.strip().lower()] = value.strip()
    return {}, text            # no closing marker: treat it all as body


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader   # only needed when a PDF is actually present

    return "\n\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)


def _document(path: Path) -> Document | None:
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
    elif suffix == ".pdf":
        sidecar = path.with_name(path.name + ".meta")
        meta = parse_front_matter(sidecar.read_text(encoding="utf-8"))[0] if sidecar.exists() else {}
        body = _read_pdf(path)
    else:
        return None
    if not body.strip():
        return None
    return Document(
        id=meta.get("id") or path.stem,
        title=meta.get("title") or path.stem.replace("_", " ").replace("-", " "),
        kind=meta.get("kind", "manual"),
        text=body.strip(),
        authors=meta.get("authors", ""),
        year=meta.get("year", ""),
        url=meta.get("url", ""),
        license=meta.get("license", ""),
        plant=meta.get("plant", "any") or "any",
        path=str(path),
    )


def load_corpus(folder: str | Path | None = None, plant: str | None = None) -> list[Document]:
    """Every document in the folder (default `knowledge/corpus/`) for this plant."""
    root = Path(folder) if folder is not None else CORPUS_DIR
    docs = []
    for path in sorted(root.glob("**/*")):
        if path.is_file():
            doc = _document(path)
            if doc is not None and doc.for_plant(plant):
                docs.append(doc)
    return docs


# --------------------------------------------------------------------------- #
# Retrieval. TF-IDF over paragraphs: small, dependency-free and good enough for a
# corpus this size. Swap in embeddings when the corpus grows past a few hundred
# documents; `search()` and `support()` are all the rest of the system calls.
# --------------------------------------------------------------------------- #
# A lone capital letter counts as a word: on TEP "C feed" and "D feed" are
# different streams. A lone lower-case letter (the article "a") does not.
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_-]+|\b[A-Z]\b")


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _WORD.findall(text)]


@dataclass
class Passage:
    doc_id: str
    title: str
    text: str
    score: float = 0.0


class Corpus:
    def __init__(self, documents: list[Document] | None = None, plant: str = "cstr",
                 folder: str | Path | None = None):
        self.plant = plant
        self.documents = documents if documents is not None else load_corpus(folder, plant=plant)
        self.passages: list[Passage] = []
        for doc in self.documents:
            for para in re.split(r"\n\s*\n", doc.text.strip()):
                para = " ".join(para.split())
                # Markdown headings organise a file for a human; they are not
                # something a hypothesis should be allowed to quote.
                # 25 characters keeps one-line table rows ("Fault 6 A Feed Loss
                # (Stream 1) & Step") while dropping stray fragments.
                if len(para) > 25 and not para.startswith("#"):
                    self.passages.append(Passage(doc.id, doc.title, para))
        self._df: dict[str, int] = {}
        self._counts: list[tuple[dict[str, int], int]] = []
        for p in self.passages:
            toks = _tokens(p.text)
            counts: dict[str, int] = {}
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            self._counts.append((counts, len(toks)))
            for t in counts:
                self._df[t] = self._df.get(t, 0) + 1
        self._n = max(len(self.passages), 1)

    def _score(self, query_tokens: set[str], i: int) -> float:
        counts, n = self._counts[i]
        if not n:
            return 0.0
        score = 0.0
        for t in query_tokens:
            if t in counts:
                idf = math.log(self._n / (1 + self._df.get(t, 0))) + 1.0
                score += counts[t] / n * idf
        return score

    def _ranked(self, query: str, k: int) -> list[tuple[int, float]]:
        q = set(_tokens(query))
        if not q:
            return []
        scored = [(i, self._score(q, i)) for i in range(len(self.passages))]
        scored = [(i, s) for i, s in scored if s > 0]
        scored.sort(key=lambda t: -t[1])
        return scored[:k]

    def search(self, query: str, k: int = 5) -> list[Passage]:
        return [Passage(self.passages[i].doc_id, self.passages[i].title, self.passages[i].text, s)
                for i, s in self._ranked(query, k)]

    def support(self, mechanism: str, readings: list[str], k: int = 1) -> dict:
        """How strongly the literature about a mechanism speaks to the alarm's readings.

        Find the passage most about the mechanism (k=1: a neighbour in a table
        must not lend its words to this one), then score it against
        the plain-English names of the readings the alarm blamed, and keep the
        best. A cause whose documents discuss exactly the instruments that moved
        scores high; one whose documents never mention them scores near zero.
        Deterministic, and cheap enough to run for every hypothesis.
        """
        q = set(_tokens(" ".join(readings)))
        best, source = 0.0, None
        for i, _ in self._ranked(mechanism, k):
            s = self._score(q, i)
            if s > best:
                best, source = s, self.passages[i].doc_id
        return {"score": best, "source_id": source}

    def get(self, doc_id: str) -> Document | None:
        return next((d for d in self.documents if d.id == doc_id), None)

    def verify_quote(self, doc_id: str, quote: str, shown=None) -> bool:
        """A citation is only real if the words are in the document.

        `shown`, if given, is how passages were rewritten before a reader saw
        them (hidden-fault numbers masked, `tools/knowledge.py`); a quote of
        the text as shown is checked against the document rewritten the same way.
        """
        doc = self.get(doc_id)
        if doc is None or not quote.strip():
            return False
        norm = lambda s: " ".join(s.lower().split())
        if norm(quote)[:160] in norm(doc.text):
            return True
        return shown is not None and norm(quote)[:160] in norm(shown(doc.text))
