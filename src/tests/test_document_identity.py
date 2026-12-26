from itertools import permutations

import pytest

from api.research_runs import _extract_live_pdf_targets, _match_source_catalog_id
from core.evidence_store import EvidenceStore
from core.research_dag import merge_branch_chunks
from core.state import SourceUnit, EvidenceSpan, normalize_evidence_unit
from agents.agent2_reader.tools.reader_pipeline import build_source_units_from_docs, resolve_covered_pdf_paths


SOURCES = [dict(id=k, path=f"/{k}/results.pdf", name="results.pdf", sha256=k.lower()*64) for k in "AB"]


def test_intersect_strong_identifiers_and_paths():
    from core.document_identity import resolve_document
    for docs in permutations(SOURCES):
        assert _match_source_catalog_id(r"\B\results.pdf", docs) == "B"
        assert _match_source_catalog_id("results", docs) is None
        assert resolve_document(docs, document_id="A", path="/B/results.pdf").status == "conflict"
        assert resolve_document(docs, document_id="B", sha256="a"*64).status == "conflict"
        assert resolve_document(docs, alias="results.pdf").status == "ambiguous"
    assert _match_source_catalog_id("unknown", SOURCES[:1]) is None
    assert _match_source_catalog_id("/B/results.pdf", SOURCES[:1]) is None
    assert not _extract_live_pdf_targets({}, {"source_units": [
        dict(doc_id="A", source_path="/B/results.pdf", text="bad target", page_no=1)
    ]}, SOURCES, role="reader")


@pytest.mark.parametrize("page", [None, 0, -1, False, True, "?", 1.5])
def test_unknown_page_survives_round_trip(page):
    unit = normalize_evidence_unit(dict(id="x", text="test", page_no=page))
    assert unit["page_no"] is None
    assert SourceUnit(**unit).to_dict()["page_no"] is None
    assert EvidenceSpan(page_no=page).to_dict()["page_no"] is None
    store = EvidenceStore()
    store.add_source_units([unit])
    assert store.sources["x"]["page_no"] is None


def test_same_sentence_distinct_locations_and_stable_parallel_merge():
    text = "The experiment   used 42 liters."
    rows = [dict(doc_id="A", page_no=4, id="u", text=text, character_offset=x, document_sha256="a"*64)
            for x in [0, 140]]
    a = merge_branch_chunks([[rows[0]], [rows[1]]])
    b = merge_branch_chunks([[rows[1]], [rows[0]]])
    assert len(a) == len(b) == 2
    assert [r["character_offset"] for r in a] == [r["character_offset"] for r in b]
    units, *_ = build_source_units_from_docs(rows, text_cleaner=lambda t: " ".join(t.split()))
    assert len(units) == 1
    assert len({p["occurrence_id"] for p in units[0].provenance}) == 2
    assert units[0].text_raw == text
    pos = units[0].text.index("42")
    assert units[0].offset_map[pos] == text.index("42")
    restored = SourceUnit(**units[0].to_dict())
    assert restored.provenance == units[0].provenance


def test_never_merge_different_content_or_link_unknown_span_to_first_unit():
    store = EvidenceStore()
    uid = dict(id="u", text="original", doc_id="D", page_no=2)
    assert store.add_source_units([uid]) == 1
    assert store.add_source_units([uid]) == 0
    with pytest.raises(ValueError):
        store.add_source_units([{**uid, "text": "different"}])
    span = dict(id="s", source_unit_id="fake", doc_id="D", page_no=2, quote="original")
    store.add_evidence_spans([span])
    assert store._resolve_span_and_unit("s")[1] is None
    with pytest.raises(ValueError):
        store.add_evidence_spans([{**span, "quote": "different"}])


def test_reader_stops_on_strong_conflict(tmp_path):
    doc = tmp_path / "A.pdf"
    doc.write_bytes(b"current")
    unit = dict(doc_id="A", source_path=str(doc), document_sha256="a"*64)
    assert resolve_covered_pdf_paths([str(doc)], [unit]) == set()


def test_evidence_store_upgrades_raw_retrieval_chunk_to_reader_cleaned_unit():
    raw_table = "Table 6: Performance\n| Gross Profit |  |  |\n| --- | --- | --- |"
    raw_chunk = dict(
        id="doc_1_Maize_p14_t1",
        doc_id="doc_1_Maize",
        page_no=14,
        text=raw_table,
        unit_type="table",
        extraction_method="table_booktabs",
    )
    cleaned_units, *_ = build_source_units_from_docs(
        [raw_chunk],
        text_cleaner=lambda s: " ".join(s.split()),
    )
    assert len(cleaned_units) == 1
    cleaned_dict = cleaned_units[0].to_dict()
    assert cleaned_dict["text"] != raw_table
    assert cleaned_dict["text_raw"] == raw_table

    # Pre-Reader retrieval DAG snapshot followed by Reader SourceUnit snapshot must upgrade cleanly
    store = EvidenceStore()
    store.add_source_units([raw_chunk])
    store.add_source_units([cleaned_dict])
    assert store.sources["doc_1_Maize_p14_t1"]["text"] == cleaned_dict["text"]
    assert store.sources["doc_1_Maize_p14_t1"]["context_hash"] == cleaned_dict["context_hash"]
    assert store.sources["doc_1_Maize_p14_t1"]["provenance"][0]["context_hash"] == cleaned_dict["context_hash"]

    # Re-observing the raw chunk must preserve the Reader-normalized SourceUnit
    store.add_source_units([raw_chunk])
    assert store.sources["doc_1_Maize_p14_t1"]["text"] == cleaned_dict["text"]

    # Two conflicting non-raw rewrites sharing the same ID must still fail closed
    with pytest.raises(ValueError, match="Conflicting source unit ID"):
        store.add_source_units([{**cleaned_dict, "text": "Table 6: tampered", "context_hash": ""}])

