"""The offline demo replay is built only from recorded files, and gives nothing away.

It needs no data, model or network, so it runs everywhere, including machines
without the TEP parquet files.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "scripts"))

import build_demo_replay as replay  # noqa: E402


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    traces = [SRC / "results" / f"demo_{c['fault']}_run{c['run']}.txt" for c in replay.CASES]
    if not all(t.exists() for t in traces):
        pytest.skip("demo traces not recorded yet (run scripts/check_demos.py)")
    out = tmp_path_factory.mktemp("demo") / "replay.html"
    old, replay.OUT = replay.OUT, out
    try:
        assert replay.main() == 0
    finally:
        replay.OUT = old
    html = out.read_text(encoding="utf-8")
    data = json.loads(re.search(r"const DATA = (\{.*?\});\n", html, re.S).group(1))
    return html, data


def test_three_cases_each_with_a_verdict(page):
    _, data = page
    assert [c["fault"] for c in data["cases"]] == [c["fault"] for c in replay.CASES]
    for c in data["cases"]:
        assert c["steps"][0]["tool"] == "physics_checks"
        assert any(s["tone"] == "verdict" for s in c["steps"]), c["fault"]


def test_verdicts_are_copied_not_invented(page):
    _, data = page
    for c in data["cases"]:
        trace = (SRC / "results" / f"demo_{c['fault']}_run{c['run']}.txt").read_text(encoding="utf-8")
        assert f"verdict: {c['verdict']}" in trace
        assert len(c["steps"]) - 1 == c["calls"]


def test_no_hidden_fault_number_on_screen_before_reveal(page):
    _, data = page
    hidden = re.compile(r"idv\s?\(?(1|5|7|11|13)\)?(?!\d)", re.I)
    for c in data["cases"]:
        for s in c["steps"]:
            assert not hidden.search(s["reason"]), (c["fault"], s["n"], s["reason"])
            assert not hidden.search(s["text"]), (c["fault"], s["n"], s["text"])


def test_page_is_self_contained(page):
    html, _ = page
    assert "http://" not in html and "https://" not in html
    assert "<script src" not in html
