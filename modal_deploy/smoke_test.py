"""End-to-end smoke test for the deployed Modal Dual-L4 Specialist Server."""

from __future__ import annotations

import json
import sys
import urllib.request


def _request(url: str, payload: dict | None = None, token: str = "") -> tuple[dict, dict]:
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    method = "GET"
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=420) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        return body, dict(resp.headers.items())


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python modal_deploy/smoke_test.py <MODAL_BASE_URL> [REMOTE_INFERENCE_TOKEN]")
        return 1
    base = sys.argv[1].rstrip("/")
    token = sys.argv[2] if len(sys.argv) >= 3 else ""

    print(f"1. Checking GET {base}/health ...")
    health, _ = _request(f"{base}/health", token=token)
    print("   OK:", json.dumps(health, ensure_ascii=False)[:350])
    assert health.get("ready") is True

    print(f"2. Checking POST {base}/api/embed (Container 1: Qwen3-Embedding-8B BF16+SDPA) ...")
    emb, _ = _request(
        f"{base}/api/embed",
        {"texts": ["Deep learning for imbalanced data classification"]},
        token=token,
    )
    dim = len(emb["embeddings"][0])
    print(f"   OK: model={emb['model']} dim={dim}")
    assert dim in (1024, 2048, 4096)

    print(f"3. Checking POST {base}/api/rerank (Container 2: Qwen3-Reranker-4B + LoRA) ...")
    rk, _ = _request(
        f"{base}/api/rerank",
        {
            "query": "What accuracy did Transfer Learning ResNet-18 achieve?",
            "candidates": [
                "Transfer Learning with ResNet-18 achieved 95.20% accuracy and 95.19% F1-score.",
                "The dataset contains images of cats and dogs collected from public repositories.",
            ],
        },
        token=token,
    )
    print(f"   OK: model={rk['model']} tuned_lora={rk.get('tuned_lora')} scores={[round(s, 4) for s in rk['scores']]}")
    assert rk["ranked_indices"][0] == 0

    print(f"4. Checking POST {base}/api/factcheck (Container 2: XLM-R fine-tuned NLI) ...")
    fc, hdr = _request(
        f"{base}/api/factcheck",
        {
            "context": "Phương pháp Transfer Learning với mô hình ResNet-18 đạt độ chính xác 95.20% và F1-score 95.19%.",
            "claims": ["Transfer Learning với ResNet-18 đạt độ chính xác 95,20%."],
        },
        token=token,
    )
    ev = fc["evaluations"][0]
    print(f"   OK: model={hdr.get('X-Research-Model') or hdr.get('x-research-model')} verdict={ev['verdict']} conf={ev['confidence']:.3f}")
    assert ev["verdict"] == "SUPPORT"

    print(f"5. Checking POST {base}/api/generate (Container 3: Qwen3-32B dedicated L4) ...")
    gen, _ = _request(
        f"{base}/api/generate",
        {
            "prompt": 'Return ONLY valid JSON: {"status": "ok"}',
            "max_tokens": 32,
            "temperature": 0.0,
        },
        token=token,
    )
    print(f"   OK: generate response={gen['text'][:120]!r}")
    print("\nALL 5 MODAL TRIPLE-L4 CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
