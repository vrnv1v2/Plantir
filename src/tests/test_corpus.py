"""Tests for the folder-based reading list and the priors it sets. No network."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from faultlab.knowledge.corpus import CORPUS_DIR, Corpus, load_corpus, parse_front_matter  # noqa: E402
from faultlab.plant import catalog, tep_dictionary  # noqa: E402

REQUIRED = ("id", "title", "authors", "year", "url", "license", "kind", "plant")


@pytest.mark.parametrize("path", sorted(p.name for p in CORPUS_DIR.glob("*.md")))
def test_every_document_has_a_full_header(path):
    meta, body = parse_front_matter((CORPUS_DIR / path).read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED if k not in meta]
    assert not missing, f"{path} lacks {missing}"
    assert meta["kind"] in {"paper", "manual", "dataset-doc"}
    assert meta["plant"] in {"cstr", "tep", "any"}
    assert meta["license"], f"{path}: record the license, even if it is 'unknown'"
    if meta["plant"] == "tep":
        assert meta["url"].startswith("https://"), f"{path}: a TEP source needs its URL"
    assert body.strip()


def test_ids_are_unique():
    ids = [d.id for d in load_corpus()]
    assert len(ids) == len(set(ids))


def test_plants_see_only_their_own_documents():
    assert {d.plant for d in Corpus(plant="cstr").documents} == {"cstr"}
    assert {d.plant for d in Corpus(plant="tep").documents} == {"tep"}


def test_dropping_a_file_in_is_enough(tmp_path):
    (tmp_path / "new.md").write_text(
        "---\nid: new-note\ntitle: A new note\nauthors: me\nyear: 2026\nurl: https://example.org\n"
        "license: CC BY 4.0\nkind: manual\nplant: tep\n---\n\n## A heading\n\n"
        "The stripper steam valve was seen cycling during the night shift.\n",
        encoding="utf-8")
    (tmp_path / "other.md").write_text("---\nid: cstr-only\nplant: cstr\n---\n\nSomething about the jacket.\n",
                                       encoding="utf-8")
    corpus = Corpus(plant="tep", folder=tmp_path)
    assert [d.id for d in corpus.documents] == ["new-note"]
    assert corpus.verify_quote("new-note", "stripper steam valve was seen cycling")
    # Headings organise the file; they are not quotable passages.
    assert all(not p.text.startswith("#") for p in corpus.passages)


def test_every_disclosed_tep_fault_has_its_own_passage():
    corpus = Corpus(plant="tep")
    for d in tep_dictionary.DISTURBANCES.values():
        hits = corpus.search(catalog.literature_query("tep", d.id), k=1)
        if d.cause_disclosed:
            assert hits and f"Fault {d.idv} " in hits[0].text, f"{d.id} -> {hits[0].text if hits else None}"
        else:
            assert not hits, f"{d.id} should have no document: its cause was never disclosed"


def test_support_follows_the_alarm_readings():
    corpus = Corpus(plant="tep")
    cooling = ["Reactor cooling water flow valve", "Reactor temperature"]
    feed = ["A feed flow (stream 1)", "A feed flow valve (stream 1)"]
    q = lambda k: catalog.literature_query("tep", k)
    assert corpus.support(q("idv4"), cooling)["score"] > corpus.support(q("idv6"), cooling)["score"]
    assert corpus.support(q("idv6"), feed)["score"] > corpus.support(q("idv4"), feed)["score"]
    assert corpus.support(q("idv4"), cooling) == corpus.support(q("idv4"), cooling)   # deterministic


def test_add_paper_reads_citation_tags():
    import add_paper

    page = ('<meta name="citation_title" content="A Paper &amp; More" />'
            '<meta name="citation_author" content="Doe, Jane" />'
            '<meta name="citation_author" content="Roe, Rich" />'
            '<meta name="citation_date" content="2025/03/01" />'
            '<meta name="citation_abstract" content="We   study things." />'
            '<a href="http://creativecommons.org/licenses/by/4.0/">license</a>')
    info = add_paper.parse_page(page)
    assert info == {"title": "A Paper & More", "authors": "Jane Doe, Rich Roe", "year": "2025",
                    "abstract": "We study things.", "license": "CC BY 4.0"}
    text = add_paper.render(info, doc_id="x", url="https://arxiv.org/abs/1", plant="tep", kind="paper")
    meta, body = parse_front_matter(text)
    assert all(k in meta for k in REQUIRED) and "We study things." in body
    assert add_paper.resolve("2412.14492") == ("https://arxiv.org/abs/2412.14492", "2412.14492")
