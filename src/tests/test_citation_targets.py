import hashlib
from pathlib import Path

import fitz
import pytest
from fastapi import HTTPException

from api.app import get_document_file, get_document_figure, get_document_region_crop
from api.research_runs import _extract_live_pdf_targets
from core.pdf_ingest import build_pdfjs_region_descriptor


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_crop_page_viewport(tmp_path, angle):
    path = tmp_path / "crop.pdf"
    with fitz.open() as doc:
        page = doc.new_page(width=640, height=850)
        page.set_cropbox(fitz.Rect(20, 30, 620, 830))
        page.set_rotation(angle)
        doc.save(path)
    raw = [25, 30, 210, 58]
    descriptor = build_pdfjs_region_descriptor(path, 1, raw)
    assert descriptor["crop_box"] == [20, 30, 620, 830]
    assert descriptor["page_rotation"] == angle
    assert descriptor["bbox"] == raw
    with fitz.open(path) as doc:
        page = doc[0]
        for scale in (0.75, 1, 1.5, 2):
            expected = fitz.Rect(raw) * page.rotation_matrix * fitz.Matrix(scale, scale)
            width, height = descriptor["page_size"]
            actual = [x * scale * size for x, size in zip(descriptor["normalized_bbox"], [width, height] * 2)]
            assert actual == pytest.approx(list(expected), abs=0.25)
    for box in ([0, 0, 600, 800], [100, 100, 640, 860], [0, 0, float("nan"), 1], [4, 4, 1, 2]):
        assert build_pdfjs_region_descriptor(path, 1, box) is None


def test_old_version_never_returns_new_bytes(research_db, tmp_path):
    path = tmp_path / "anchor.pdf"
    path.write_bytes(Path(__file__).with_name("fixtures").joinpath("review.pdf").read_bytes())
    research_db.save_document("R", path.name, str(path), path.stat().st_size, doc_type="pdf")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert get_document_file("R", sha256=sha).body == path.read_bytes()
    path.write_bytes(b"replacement")
    for fn, args in [(get_document_file, ()), (get_document_figure, ("figure",)),
                     (get_document_region_crop, (1, "10,10,50,50"))]:
        with pytest.raises(HTTPException) as exc:
            fn("R", *args, sha256=sha)
        assert exc.value.status_code == 409


def test_citation_requires_final_writer_reference():
    docs = [dict(id="a", path="paper.pdf", sha256="1" * 64)]
    span = dict(id="e", doc_id="a", page_no=2, quote="A statement with enough content.")
    output = {"evidence_spans": [span]}
    for role in ["summarizer", "fact_checker", "writer"]:
        assert not _extract_live_pdf_targets({}, output, docs, role=role)[0]["is_cited"]
    output["written_report_data"] = {"citation_references": [{"evidence_id": "e", "ref_id": 1}]}
    target = _extract_live_pdf_targets({}, output, docs, role="writer")[0]
    assert target["is_cited"] and target["document_sha256"] == "1" * 64
