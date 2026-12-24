"""CPU-only embedding contract tests. No pretrained weights or remote endpoints."""
import json
import sys
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import fitz
import httpx
import pytest
from fastapi.testclient import TestClient

from agents.agent1_retrieval.tools import vector_index, worker_capabilities as caps
from agents.agent1_retrieval.tools.remote_dense import RemoteDenseRetriever
from agents.agent1_retrieval.tools.semantic_pipeline import enhance_with_dense_and_rerank
from core.config import RunConfig, settings, use_run_config
from kaggle import kaggle_finetune_server as kaggle
from modal_deploy import modal_server as modal

MODEL = "Qwen/Qwen3-Embedding-8B"
URL = "https://worker.invalid"


@pytest.fixture(autouse=True)
def isolated_limits(monkeypatch):
    monkeypatch.setenv("MODAL_SERVERLESS_MODE", "true")
    monkeypatch.delenv("REMOTE_DENSE_MAX_CHARS", raising=False)
    caps.clear_worker_capabilities_cache()
    yield
    caps.clear_worker_capabilities_cache()


def _response(texts, revision):
    return httpx.Response(200, json={
        "model": MODEL, "revision": revision, "dimension": 1024,
        "embeddings": [[1.0] + [0.0] * 1023 for _ in texts],
    })


@pytest.mark.parametrize("url", [URL, URL + "/proxy.modal.run", "https://x.modal.run.invalid"])
def test_modal_webapp_to_legacy_kaggle(monkeypatch, url):
    caps.register_worker_capabilities(url, {"capabilities": {"embedding": True}})
    monkeypatch.setenv("REMOTE_DENSE_MAX_CHARS", "8192")
    seen = []

    def check(request):
        body = json.loads(request.content)
        validated = kaggle.EmbedRequest(**body)
        seen.append((validated.input_type, len(validated.texts[0])))
        return _response(validated.texts, "a" * 40)

    with httpx.Client(transport=httpx.MockTransport(check)) as client:
        RemoteDenseRetriever().rank("q" * 8192, [{"text": "p" * 8192}], top_k=1,
                                    client=client, url=url, model=MODEL, timeout=10)
    assert seen == [("query", 4096), ("passage", 1400)]


def test_worker_limit_override_and_expiry(monkeypatch):
    clock = SimpleNamespace(monotonic=lambda: 10)
    monkeypatch.setattr(caps, "time", clock)
    direct = "https://worker.modal.direct"
    assert caps.resolve_embedding_max_chars(direct, MODEL) == 8192
    caps.register_worker_capabilities(direct, {"worker_capabilities": {"max_embedding_chars": 1024}})
    assert caps.resolve_embedding_max_chars(direct, MODEL) == 1024
    assert caps.resolve_embedding_query_max_chars(direct) == 1024
    caps.register_worker_capabilities(URL, {"worker_capabilities": {
        "max_embedding_tokens": 2048, "max_embedding_chars": 8192,
    }})
    assert caps.resolve_embedding_max_chars(URL, MODEL) == 8192
    assert caps.resolve_embedding_query_max_chars(URL) == 8192
    clock.monotonic = lambda: 11 + caps._CAP_TTL_SECONDS
    assert caps.resolve_embedding_max_chars(URL, MODEL) == 1400
    assert caps.resolve_embedding_query_max_chars(URL) == 4096
    assert caps.resolve_embedding_query_max_chars(direct) == 1024
    caps.register_worker_capabilities(direct, {"capabilities": {"embedding": True}})
    assert caps.resolve_embedding_max_chars(direct, MODEL) == 1400
    assert caps.resolve_embedding_query_max_chars(direct) == 4096


@pytest.mark.parametrize("suffix", ["modal.run", "modal.direct"])
def test_modal_expiry_reuses_sqlite_passages_without_reprobing(tmp_path, monkeypatch, suffix):
    clock = SimpleNamespace(monotonic=lambda: 0)
    monkeypatch.setattr(caps, "time", clock)
    url = f"https://worker.{suffix}"
    caps.register_worker_capabilities(url + "/", {"worker_capabilities": {
        "max_embedding_chars": 8192, "max_embedding_tokens": 2048, "max_embedding_batch": 32,
    }})
    index = vector_index.PersistentVectorIndex(tmp_path / "ttl.db")
    sha = "a" * 64
    chunks = [
        {"id": "short", "text": "short", "document_sha256": sha},
        {"id": "long", "text": "x" * 8192, "document_sha256": sha},
    ]
    calls = []

    def respond(request):
        assert request.url.path == "/api/embed"
        body = json.loads(request.content)
        calls.append((body["input_type"], list(map(len, body["texts"]))))
        return _response(body["texts"], "b" * 40)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        def rank(query):
            return index.rank_full_document_pool(
                query, chunks, top_k=2, client=client, url=url, model=MODEL, timeout=10,
            )[2]

        assert rank("first")["embedded_now"] == 2
        clock.monotonic = lambda: caps._CAP_TTL_SECONDS + 1
        meta = rank("q" * 8192)
        assert meta["embedded_now"] == 0 and meta["cache_hits"] == 2
        assert calls == [("query", [5]), ("passage", [5, 8192]), ("query", [8192])]
        assert [row["state"] for row in index.get_status(sha)] == ["READY"]
        assert caps.resolve_embedding_batch_size(url, default_batch=32) == 32


@pytest.mark.parametrize("limits, expected", [
    ({}, (4096, 1400, 16)),
    ({"max_embedding_chars": 1024, "max_embedding_tokens": 2048, "max_embedding_batch": 3}, (1024, 1024, 3)),
    ({"max_embedding_chars": 8192, "max_embedding_tokens": 512}, (8192, 1400, 16)),
    ({"max_embedding_chars": 16384, "max_embedding_tokens": 4096, "max_embedding_batch": 64}, (8192, 8192, 32)),
])
def test_expired_modal_limits_respect_worker_and_host(monkeypatch, limits, expected):
    clock = SimpleNamespace(monotonic=lambda: 0)
    monkeypatch.setattr(caps, "time", clock)
    url = "https://worker.modal.run"
    caps.register_worker_capabilities(url, {"worker_capabilities": limits} if limits else {"status": "online"})
    clock.monotonic = lambda: caps._CAP_TTL_SECONDS + 1
    assert (
        caps.resolve_embedding_query_max_chars(url),
        caps.resolve_embedding_max_chars(url, MODEL),
        caps.resolve_embedding_batch_size(url, default_batch=64),
    ) == expected


def test_kaggle_explicit_input_type_and_cache_settings(monkeypatch):
    model = SimpleNamespace(_is_qwen3_embedding=True, _embedding_max_tokens=384)
    monkeypatch.setattr(kaggle, "torch", SimpleNamespace(inference_mode=nullcontext))
    monkeypatch.setattr(kaggle, "_models", {"embedding": model})
    assert kaggle.healthcheck()["worker_capabilities"]["max_embedding_tokens"] == 384
    seen = []

    class Tokenized(Exception):
        pass

    def tokenizer(texts, **kwargs):
        assert kwargs["max_length"] == 384
        seen.extend(texts)
        raise Tokenized

    for role, text in [("passage", "short"), ("query", "q" * 400)]:
        with pytest.raises(Tokenized):
            kaggle.encode_dense_embeddings(model, tokenizer, [text], input_type=role)
    assert seen == ["short", f"Instruct: {kaggle.QWEN_RETRIEVAL_INSTRUCT}\nQuery:" + "q" * 400]
    kwargs = dict(adapter=None, dtype="fp16", quantization=None, max_tokens=384)
    revision = kaggle._embedding_cache_revision(MODEL, "a" * 40, **kwargs)
    kwargs["quantization"] = {"bits": 4}
    assert revision != kaggle._embedding_cache_revision(MODEL, "a" * 40, **kwargs)
    kwargs["quantization"] = None
    monkeypatch.setattr(kaggle, "EMBEDDING_DIMENSION", 2048)
    assert revision != kaggle._embedding_cache_revision(MODEL, "a" * 40, **kwargs)


def test_kaggle_real_adapter_fingerprint_and_sqlite_invalidation(tmp_path, monkeypatch):
    # Exercise the loader, replacing only the external model libraries.
    monkeypatch.setattr(kaggle, "_models", {})
    monkeypatch.setattr(kaggle, "_tokenizers", {})
    monkeypatch.setattr(kaggle, "_embedding_revision", None)
    monkeypatch.setattr(kaggle, "_cuda_device_count", lambda: 0)
    monkeypatch.setattr(kaggle, "torch", SimpleNamespace(float32="float32"))
    monkeypatch.setenv("SKIP_DRIVE_LORA_BUNDLE", "false")
    monkeypatch.setenv("EMBEDDING_REVISION", "a" * 40)
    monkeypatch.setenv("KAGGLE_EMBEDDING_MODEL", MODEL)
    monkeypatch.setenv("EMBEDDING_MAX_TOKENS", "384")
    monkeypatch.setattr(kaggle, "find_weight_path", lambda name: str(tmp_path))
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    weights = tmp_path / "adapter_model.safetensors"
    weights.write_bytes(b"version1")

    def load_base(name, **kwargs):
        assert kwargs["revision"] == "a" * 40
        model = SimpleNamespace(config=SimpleNamespace(hidden_size=4096), eval=lambda: None)
        model.to = lambda device: model
        return model

    fake = SimpleNamespace(
        AutoModel=SimpleNamespace(from_pretrained=load_base),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: SimpleNamespace(pad_token="pad")),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(
        PeftModel=SimpleNamespace(from_pretrained=lambda model, directory: model),
    ))

    def reload_revision():
        kaggle._models.clear()
        return kaggle.load_embedding_model()[2]

    revision = reload_revision()
    assert revision == reload_revision()
    assert revision != "a" * 40
    index = vector_index.PersistentVectorIndex(tmp_path / "test.db")
    chunks = [{"id": "c1", "text": "sample", "document_sha256": "d" * 64}]

    def respond(request):
        return _response(json.loads(request.content)["texts"], revision)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        def rank():
            return index.rank_full_document_pool(
                "q", chunks, top_k=1, client=client, url=URL, model=MODEL, timeout=10,
            )[2]["embedded_now"]

        assert [rank(), rank()] == [1, 0]
        weights.write_bytes(b"version2")
        revision = reload_revision()
        assert [rank(), rank()] == [1, 0]
        monkeypatch.setenv("EMBEDDING_MAX_TOKENS", "512")
        assert kaggle._embedding_token_limit() == 384  # still the running encoder
        revision = reload_revision()
        assert kaggle._embedding_token_limit() == 512
        assert [rank(), rank()] == [1, 0]
        monkeypatch.setenv("SKIP_DRIVE_LORA_BUNDLE", "true")
        revision = reload_revision()
        assert [rank(), rank()] == [1, 0]


def test_modal_cpu_tokenizer_truncation_and_query_prefix(monkeypatch):
    torch = pytest.importorskip("torch")
    tokens = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    raw = tokens.Tokenizer(tokens.models.WordLevel({"[UNK]": 0, "[PAD]": 1, "x": 2}, unk_token="[UNK]"))
    raw.pre_tokenizer = tokens.pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="[PAD]", unk_token="[UNK]", padding_side="left",
    )
    lengths = []

    class Encoder:
        device = "cpu"

        def __call__(self, input_ids, attention_mask, use_cache, **kwargs):
            assert use_cache is False
            lengths.extend(attention_mask.sum(1).tolist())
            return SimpleNamespace(last_hidden_state=torch.ones((*input_ids.shape, 2)))

    worker = SimpleNamespace(tokenizer=tokenizer, model=Encoder(), model_id=MODEL, dim=2,
                             lock=threading.Lock(), max_tokens=modal.EMBEDDING_MAX_TOKENS, revision="b" * 40)
    texts = [" ".join(["x"] * n) for n in (2047, 2048, 2049)]
    result = modal._embed_with_backoff(worker, texts, "passage")
    assert lengths == [2047, 2048, 2048]
    assert result["tokens"] == sum(lengths)
    assert result["truncated_inputs"] == 1
    assert len(result["embeddings"]) == 3
    monkeypatch.setenv("REMOTE_INFERENCE_TOKEN", "local")
    worker._embed_local = lambda texts, input_type: modal._embed_with_backoff(worker, texts, input_type)
    gateway = SimpleNamespace(_embed_remote=worker._embed_local)
    for app in (modal.build_embedding_fastapi_app(worker), modal.build_specialist_fastapi_app(gateway)):
        response = TestClient(app).post(
            "/api/embed", headers={"Authorization": "Bearer local"},
            json={"texts": texts, "input_type": "passage"},
        )
        assert response.status_code == 200
        assert response.headers["X-Research-Truncated-Inputs"] == "1"
        assert int(response.headers["X-Research-Input-Tokens"]) == 2047 + 2048 + 2048
    result = modal._embed_with_backoff(worker, [texts[0]], "query")
    assert lengths[-1] == 2048
    assert result["truncated_inputs"] == 1


def test_modal_oom_retries_only_unfinished_batches(monkeypatch):
    class OOM(RuntimeError):
        pass

    cleared = []
    calls = []
    cuda = SimpleNamespace(OutOfMemoryError=OOM, empty_cache=lambda: cleared.append(True))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, inference_mode=nullcontext))
    monkeypatch.setattr(modal, "EMBEDDING_BATCH_SIZE", 4)
    worker = SimpleNamespace(lock=threading.Lock(), model_id=MODEL, revision="c" * 40, dim=1, max_tokens=2048)

    def encode(worker, sub):
        calls.append(list(sub))
        assert worker.max_tokens == 2048
        if sub[0] == "fail" or (sub[0] == "4" and len(sub) > 2):
            raise OOM()
        if sub[0] == "other":
            raise ValueError("bad input")
        return [[float(x)] for x in sub], len(sub) * 10, len(sub)

    monkeypatch.setattr(modal, "_encode_embedding_batch", encode)
    texts = list("012345678")
    result = modal._embed_with_backoff(worker, texts, "passage")
    assert calls == [texts[:4], texts[4:8], texts[4:6], texts[6:8], texts[8:]]
    assert result["embeddings"] == [[float(x)] for x in texts]
    assert result["tokens"] == 90
    assert result["truncated_inputs"] == 9
    assert cleared == [True]
    with pytest.raises(OOM):
        modal._embed_with_backoff(worker, ["fail"], "passage")
    assert calls.count(["fail"]) == 1
    assert cleared == [True, True]
    with pytest.raises(ValueError):
        modal._embed_with_backoff(worker, ["other", "other"], "passage")
    assert cleared == [True, True]


def test_terminal_oom_cleans_worker_before_503_and_allows_next_request(monkeypatch):
    class OOM(RuntimeError):
        pass

    worker = SimpleNamespace(lock=threading.Lock(), model_id=MODEL, revision="e" * 40, dim=1)
    cleanup = []

    def empty_cache():
        cleanup.append((worker.lock.locked(), sys.exc_info()[0]))

    def encode(worker, sub):
        if sub == ["fail"]:
            raise OOM("single input")
        return [[1.0]], 1, 0

    cuda = SimpleNamespace(OutOfMemoryError=OOM, empty_cache=empty_cache)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, inference_mode=nullcontext))
    monkeypatch.setattr(modal, "_encode_embedding_batch", encode)
    monkeypatch.setenv("REMOTE_INFERENCE_TOKEN", "offline")
    worker._embed_local = lambda texts, input_type: modal._embed_with_backoff(worker, texts, input_type)
    gateway = SimpleNamespace(_embed_remote=worker._embed_local)
    for app in (modal.build_embedding_fastapi_app(worker), modal.build_specialist_fastapi_app(gateway)):
        with TestClient(app, headers={"Authorization": "Bearer offline"}) as client:
            response = client.post("/api/embed", json={"texts": ["fail"], "input_type": "passage"})
            assert response.status_code == 503 and "single input" in response.json()["detail"]
            assert client.post("/api/embed", json={"texts": ["ok"]}).status_code == 200
    assert cleanup == [(True, None), (True, None)]


def test_upload_then_two_dense_queries(tmp_path, research_db, monkeypatch):
    from api import app as api_module, auth
    from core.tools import load_or_parse_selected_pdf

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(uploads))
    monkeypatch.setattr(auth, "AUTH_SECRET_PASSWORD", "offline")
    monkeypatch.setattr(auth, "AUTH_DEV_MODE", False)
    monkeypatch.setattr(auth, "_sessions", {})
    index = vector_index.PersistentVectorIndex(tmp_path / "lazy.db")
    monkeypatch.setattr(vector_index, "get_persistent_vector_index", lambda: index)
    with fitz.open() as doc:
        doc.new_page().insert_text((72, 100), "Research sample. The measured precision was 87 percent.")
        pdf = doc.tobytes()
    with TestClient(api_module.app, base_url="https://workspace.test") as client:
        assert client.post("/api/auth/login", json={"password": "offline"}).status_code == 200
        response = client.post("/api/documents/upload", files={"file": ("sample.pdf", pdf, "application/pdf")})
        assert response.status_code == 200
    assert not (tmp_path / "lazy.db").exists()
    chunks = load_or_parse_selected_pdf(str(next(uploads.rglob("*.pdf"))))
    assert chunks and chunks[0]["document_sha256"] == response.json()["sha256"]
    calls = []

    def respond(request):
        payload = json.loads(request.content)
        calls.append(payload["input_type"])
        return _response(payload["texts"], "d" * 40)

    config = RunConfig.capture(remote_embedding_url=URL).with_overrides(
        PERSISTENT_VECTOR_INDEX_ENABLED=True, EMBEDDING_MODEL=MODEL,
    )
    with use_run_config(config), httpx.Client(transport=httpx.MockTransport(respond)) as client:
        for query, expected in [("What precision?", len(chunks)), ("What was measured?", 0)]:
            _, trace, _ = enhance_with_dense_and_rerank(
                query, [], chunks, top_k=1, http_client=client, enable_kaggle_dense=True,
            )
            assert trace["persistent_index"] is True
            assert trace["embedded_now"] == expected
            assert trace["cache_hits"] == len(chunks) - expected
    assert calls == ["query", "passage", "query"]
