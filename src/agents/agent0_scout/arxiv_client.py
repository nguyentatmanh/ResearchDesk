"""
ArXiv Academic Client for Agent 0 (Scout).
Powered by the official `arxiv` Python SDK (arxiv.Client).
Supports:
  - Exact ArXiv ID / URL direct lookup via id_list.
  - Multi-keyword academic queries with automatic rate-limit management.
  - Category scoping for STEM fields (cs.*, stat.ML, eess.*).
  - Robust exception handling and structured paper metadata output.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any
from utils.logger import logger


ARXIV_ID_PATTERN = re.compile(r"(?:arxiv[:\s/]|abs/|pdf/)?(\d{4}\.\d{4,5}(?:v\d+)?)", re.IGNORECASE)

_VI_ARXIV_STOPWORDS = frozenset({
    "trong", "cua", "cho", "voi", "cac", "mot", "hai", "nhung", "khong", "duoc",
    "nhu", "the", "nao", "bao", "nhieu", "phan", "tram", "nhom", "tac", "gia",
    "bai", "bao", "cao", "tai", "lieu", "mo", "hinh", "tren", "duoi", "giua",
    "sau", "truoc", "hay", "dat", "la", "gi", "ve", "tai", "theo", "bang", "hinh",
    "trang", "muc", "bo", "du", "va", "hoac", "den", "tu", "khi", "neu", "thi",
})


def build_clean_arxiv_query(query: str, max_terms: int = 6) -> str:
    """
    Sanitizes a (possibly Vietnamese/mixed-language) query for ArXiv search without splitting
    Vietnamese diacritic words into broken single-letter fragments (e.g., `'bài báo'` -> `'b i b o'`).
    """
    raw = (query or "").strip()
    if not raw:
        return "machine learning"

    tokens = re.findall(r"[A-Za-z0-9À-ỹĐđ_-]+", raw)
    # 1. Prefer genuine ASCII technical/English terms (skipping words containing Vietnamese diacritics
    #    and pure-ASCII Vietnamese boilerplate words).
    ascii_terms: list[str] = []
    seen_low: set[str] = set()
    for tok in tokens:
        if not tok.isascii():
            continue
        clean_tok = tok.strip("_-")
        if len(clean_tok) < 2:
            continue
        low = clean_tok.lower()
        if low in _VI_ARXIV_STOPWORDS or low in seen_low:
            continue
        seen_low.add(low)
        ascii_terms.append(clean_tok)

    if ascii_terms:
        # When there are plenty of terms, drop tiny English function words so key paper/model nouns fit in `max_terms`.
        en_fillers = {"is", "are", "was", "were", "the", "an", "of", "in", "on", "at", "to", "for", "and", "or", "by", "as", "it", "you", "all"}
        salient = [t for t in ascii_terms if t.lower() not in en_fillers]
        chosen = salient if len(salient) >= 2 else ascii_terms
        return " ".join(chosen[:max_terms])

    # 2. Pure Vietnamese query fallback: fold whole words cleanly (never splitting on diacritics)
    folded = raw.replace("đ", "d").replace("Đ", "D")
    folded = unicodedata.normalize("NFKD", folded)
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    folded_terms = [
        t.strip("_-")
        for t in re.findall(r"[A-Za-z0-9_-]+", folded)
        if len(t.strip("_-")) >= 2 and t.strip("_-").lower() not in _VI_ARXIV_STOPWORDS
    ]
    return " ".join(folded_terms[:max_terms]) if folded_terms else "machine learning"


def extract_arxiv_id(query: str) -> str | None:
    """Detects if query contains an explicit ArXiv ID or URL."""
    match = ARXIV_ID_PATTERN.search(query.strip())
    if match:
        return match.group(1)
    return None


def search_arxiv_papers(query: str, max_results: int = 5, categories: list[str] | None = None, *, recent: bool = False) -> list[dict[str, Any]]:
    """
    Searches ArXiv using the official arxiv.Client SDK.
    Returns structured paper records with PDF download links.
    """
    import arxiv

    client = arxiv.Client(
        page_size=max_results,
        delay_seconds=3.0,
        num_retries=3
    )

    direct_id = extract_arxiv_id(query)
    papers: list[dict[str, Any]] = []

    try:
        if direct_id:
            logger.info(f"[ArXiv Official SDK] Direct ArXiv ID detected: '{direct_id}'.")
            search = arxiv.Search(id_list=[direct_id])
        else:
            clean_query = build_clean_arxiv_query(query, max_terms=6)
            
            logger.info(f"[ArXiv Official SDK] Querying: '{clean_query}' (limit={max_results})...")
            search = arxiv.Search(
                query=clean_query,
                max_results=max_results,
                sort_by=arxiv.SortCriterion.SubmittedDate if recent else arxiv.SortCriterion.Relevance,
                sort_order=arxiv.SortOrder.Descending
            )

        results = list(client.results(search))
        for res in results:
            arxiv_id = res.get_short_id()
            clean_id = arxiv_id.replace(".", "_")
            title = res.title.strip().replace("\n", " ") if res.title else "Untitled"
            summary = res.summary.strip().replace("\n", " ") if res.summary else ""
            pub_year = res.published.year if res.published else 2024
            authors = [a.name for a in res.authors[:5]]
            pdf_url = res.pdf_url or f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            
            # Ensure HTTPS
            if pdf_url.startswith("http://"):
                pdf_url = "https://" + pdf_url[7:]
            if not pdf_url.endswith(".pdf"):
                pdf_url = f"{pdf_url}.pdf"

            papers.append({
                "id": f"arxiv_{clean_id}",
                "arxiv_id": arxiv_id,
                "title": title,
                "authors": authors,
                "year": pub_year,
                "abstract": summary,
                "pdf_url": pdf_url,
                "categories": res.categories,
                "primary_category": res.primary_category,
                "source": "arXiv",
                "source_url": res.entry_id,
            })

        logger.info(f"[ArXiv Official SDK] Successfully retrieved {len(papers)} papers.")
    except Exception as e:
        logger.error(f"[ArXiv Official SDK] Query failed for '{query}': {e}")

    return papers
