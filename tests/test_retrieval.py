"""Rebuild only the app's MiniLM section index, in a temporary folder."""
import hashlib
import json
import os
import re
import unicodedata
from functools import partial
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "model_cache"))
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import build_chunks
import build_index
import chunk
import extract
import metrics
import grounding
import generate
import search
from pdf_checks import verify_pdfs

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
BASELINE = 23 / 24  # Measured R05 Hit@5, recorded before selecting R02.


def check_quality(hit, decisions):
    assert hit >= 0.80, f"Hit@5 below 80%: {hit:.2%}"
    assert hit >= BASELINE - 0.05, f"Hit@5 dropped over 5 points: {hit:.2%}"
    assert decisions >= 0.85, f"Threshold decisions below 85%: {decisions:.2%}"


def test_gate_boundaries():
    check_quality(BASELINE - 0.05, 0.85)
    for hit, decisions in [(0.79, 1), (21 / 24, 1), (1, 25 / 30)]:
        with pytest.raises(AssertionError):
            check_quality(hit, decisions)


@pytest.fixture(scope="module")
def real_index(tmp_path_factory):
    verify_pdfs()
    pages = extract.extract_pages()
    assert len(pages) == 111
    cleaned = [dict(p, text=chunk.join_split_headings(chunk.clean_text(p["text"]))) for p in pages]
    sections = chunk.extract_all_sections(cleaned, chunk.find_all_headings(cleaned))
    chunk.validate_sections(sections)
    build_chunks.locate_sections(sections, build_chunks.build_page_map(pages))
    chunks = build_chunks.create_section_chunks(sections)
    build_chunks.validate_chunks(chunks, build_chunks.SECTION_SIZE, "section")
    assert len(chunks) == 435
    digest = hashlib.sha256(json.dumps(chunks, sort_keys=True).encode()).hexdigest()
    folder = tmp_path_factory.mktemp("real_search")
    (folder / "index").mkdir()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(search, "DB_DIR", folder / "index")
        patch.setattr(grounding, "DATA", folder)
        for name, records in [("pages",pages),("sections",sections),("section_chunks",chunks)]:
            (folder/f"{name}.jsonl").write_text(
                "".join(json.dumps(x,ensure_ascii=False)+"\n" for x in records),encoding="utf8")
        grounding.library.cache_clear()
        # Same real model for documents and queries, pinned to the measured revision.
        loader = partial(search.SentenceTransformer, revision=REVISION, device="cpu")
        patch.setattr(search, "SentenceTransformer", loader)
        for cached in (search.get_collection, search.get_client, search.load_model):
            cached.cache_clear()
        try:
            model = search.load_model("minilm")
            build_index.build_collection(search.get_client(), model, "minilm", "section", chunks, digest)
            yield
        finally:
            grounding.library.cache_clear()
            for cached in (search.get_collection, search.get_client, search.load_model):
                cached.cache_clear()


def retrieve(question):
    return search.search(question, model_key="minilm", method="section", top_k=5)


def test_body_text_matches_each_physical_page(real_index):
    def normal(text):
        return re.sub("[^a-z0-9]", "", unicodedata.normalize("NFKC", text).lower())

    pages = {(p["act"], p["page"]): normal(p["text"]) for p in extract.extract_pages()}
    indexed, sections = grounding.library()
    assert len(sections) == 247 and len(indexed) == 435
    for section, group, _, _ in sections:
        text = section["text"]
        assert not re.search(r"w\.e\.f\.|omitted by|struck down", text, re.I)
        for piece in section["page_map"]:
            part = normal(text[piece["start"]:piece["end"]])
            assert part and part in pages[section["act"], piece["page"]]
        if section["has_footer"]:
            # Even when a raw vector matches a footnote, the reader must use
            # the checked body and keep the original evidence coordinates.
            ranked = [dict(group[0], score=.9)]
            rows = grounding.context(f"Section {section['section']} of the {section['act']}", ranked)
            assert rows
            for row in rows:
                a, b = map(int, row["chunk_id"].split(":")[-1].split("-"))
                assert normal(row["text"]) == normal(text[a:b])
                assert row["pages"] == build_chunks.get_pages(section["page_map"], a, b)


def test_editorial_tail_requires_an_exact_page_ending():
    page = {"act": "Example", "page": 1, "text":
            "Keep this sentence.\n\n1. Subs. by Act 1 of 2020, for old wording\n(2020).\nIndiaCode"}
    tails = grounding.editorial_tails([page])
    assert tails == {("Example", 1): "(2020)."}
    for text in ["Keep (2020). This is body text.", "Keep (2019)."]:
        section = dict(act="Example", text=text, page_map=[dict(page=1, start=0, end=len(text))])
        assert grounding.reader_text(section, tails) == text


def test_real_search(real_index):
    response = retrieve("Is an agreement made through email legally valid?")
    passages = grounding.context("Is an agreement made through email legally valid?", response["results"])
    sources = {f"[S{i}]":row for i,row in enumerate(passages,1)}
    assert generate.electronic_form_only(sources)
    bad = {"claim": "An agreement made through email is legally valid.", "source": "[S1]"}
    raw = json.dumps({"status": "ANSWER", "points": [bad]})
    assert generate.check_reply(raw, sources) == ([], "missing_limit")
    accepted = dict(bad,claim=generate.ELECTRONIC_LIMIT)
    checked, reason = generate.check_reply(json.dumps({"status":"ANSWER","points":[accepted]}),sources)
    assert reason == "citation_checked" and checked[0]["page"] == 13
    assert response["threshold"] == 0.35 and response["passes_threshold"]
    assert len(response["results"]) == 5
    assert any(
        r["act"] == "Information Technology Act, 2000"
        and "10A" in r["sections"] and r["start_page"] == 13
        and "solely" in r["text"].lower()
        for r in response["results"]
    )


def test_real_quality(real_index):
    path = ROOT / "data/evaluation/tuning.jsonl"
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(cases) == 30 and {c["id"] for c in cases} == {f"T{i:02d}" for i in range(1, 31)}
    assert all(c["split"] == "tuning" and c["reviewed"] for c in cases)
    assert sum(c["answerable"] for c in cases) == 24
    pairs = [(c,retrieve(c["question"])) for c in cases]
    scores = metrics.evaluate(pairs,k=5)
    matches = []
    for c,result in pairs:
        if c["answerable"]:
            context = grounding.context(c["question"],result["results"])
            assert 1 <= len(context) <= 5
            matches.append(bool(metrics.first_hit(c,context,5)))
    print(f"Expanded context hits: {sum(matches)}/{len(matches)}")
    assert all(matches), "Expected provision lost during context selection on tuning cases"
    hit, decisions = scores["hit_at_5"], scores["decision_accuracy"]
    print(f"\nHit@5 {hit:.2%} | MRR@5 {scores['mrr_at_5']:.4f} | Decisions {decisions:.2%}")
    print("False accepts:", scores["false_accepts"], "| False refusals:", scores["false_refusals"])
    check_quality(hit, decisions)
