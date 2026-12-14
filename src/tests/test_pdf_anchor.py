import json
from pathlib import Path
import subprocess

import pytest


@pytest.fixture(scope="module")
def pdf_anchors():
    probe = Path(__file__).with_name("pdf-anchor.cjs")
    proc = subprocess.run(["node", str(probe)], capture_output=True, text=True,
                          encoding="utf-8", check=True, timeout=30)
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("case,count", [
    ("exact", 1), ("different_page", 0), ("wrong_number", 0), ("wrong_split", 0), ("duplicate", 0),
])
def test_pdf_anchor(pdf_anchors, case, count):
    result = pdf_anchors[case]
    assert result["count"] == count
    assert bool(result["ribbons"]) == bool(count)
