"""Mock/unit tests for ONNX export, GGUF quantisation, ONNX loaders and the llama.cpp client.

No real checkpoints, ONNX runtime sessions or llama.cpp binaries are required (#22, #7).
"""

from __future__ import annotations

import json
import os
import sys
import types
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from orgmemory.deploy import export_onnx, quantize
from orgmemory.llm import LlamaServerClient, LLMError
from orgmemory.retrieval import dense, rerank
from orgmemory.retrieval.dense import OnnxEncoder, checkpoint_fingerprint, make_encoder
from orgmemory.retrieval.rerank import OnnxPairScorer, make_m2, make_scorer
from orgmemory.schemas import Candidate, Chunk, QueryPlan, Resolution, TimeWindow
from orgmemory.store import Store
from orgmemory.summarize.m3 import M3Answerer, make_m3
from orgmemory.utils.config import load_config
from orgmemory.utils.runs import file_sha256

ROOT = Path(__file__).resolve().parents[1]


class Encoding:
    def __init__(self, ids: list[int]) -> None:
        self.ids = list(ids)
        self.attention_mask = [1] * len(ids)


class FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[list[object]] = []

    def encode_batch(self, items: list[object]) -> list[Encoding]:
        self.calls.append(list(items))
        out = []
        for item in items:
            if isinstance(item, tuple):
                query, passage = item
                out.append(Encoding([len(str(query)), 10, len(str(passage))]))
            else:
                out.append(Encoding([len(str(item)), 1]))
        return out


class FakeInput:
    def __init__(self, name: str) -> None:
        self.name = name


class FakeSession:
    def __init__(self, fn, inputs=("input_ids", "attention_mask")) -> None:
        self.fn = fn
        self.feeds: list[dict[str, np.ndarray]] = []
        self._inputs = [FakeInput(name) for name in inputs]

    def get_inputs(self) -> list[FakeInput]:
        return self._inputs

    def run(self, output_names, feed):
        self.feeds.append({key: np.asarray(value).copy() for key, value in feed.items()})
        return [self.fn(feed)]


def test_checkpoint_fingerprint_hashes_onnx_file(tmp_path: Path):
    model = tmp_path / "m1.onnx"
    model.write_bytes(b"onnx-one")
    first = checkpoint_fingerprint(str(model))
    assert first is not None
    model.write_bytes(b"onnx-two")
    assert checkpoint_fingerprint(str(model)) != first


def test_onnx_encoder_normalises_batches_and_adds_query_prefix(tmp_path: Path):
    model = tmp_path / "m1.onnx"
    model.write_bytes(b"onnx")
    (tmp_path / "m1.json").write_text(
        json.dumps({"query_prefix": "Q: ", "max_length": 32}), encoding="utf-8"
    )
    tokenizer = FakeTokenizer()
    session = FakeSession(
        lambda feed: np.array([[3.0, 4.0]] * len(feed["input_ids"])),
        inputs=("input_ids", "attention_mask", "token_type_ids"),
    )
    encoder = OnnxEncoder(model, batch_size=1, session=session, tokenizer=tokenizer)
    vectors = encoder.encode_corpus(["a", "bb"])
    assert vectors.shape == (2, 2)
    assert np.allclose(vectors, [[0.6, 0.8], [0.6, 0.8]])
    assert len(session.feeds) == 2
    assert set(session.feeds[0]) == {"input_ids", "attention_mask", "token_type_ids"}
    assert np.all(session.feeds[0]["token_type_ids"] == 0)
    query = encoder.encode_query("hello")
    assert np.allclose(query, [0.6, 0.8])
    assert tokenizer.calls[-1] == ["Q: hello"]


def test_make_encoder_dispatches_onnx(monkeypatch):
    class DummyOnnx:
        def __init__(self, path, batch_size=64):
            self.path, self.batch_size = path, batch_size

    monkeypatch.setattr(dense, "OnnxEncoder", DummyOnnx)
    encoder = make_encoder("artifacts/current/models/m1.onnx", batch_size=8)
    assert isinstance(encoder, DummyOnnx)
    assert encoder.path == "artifacts/current/models/m1.onnx"
    assert encoder.batch_size == 8


def test_onnx_pair_scorer_applies_sigmoid_to_logits_and_passes_pairs(tmp_path: Path):
    model = tmp_path / "m2.onnx"
    model.write_bytes(b"onnx")
    (tmp_path / "m2.json").write_text(
        json.dumps({"max_tokens": 8, "output_activation": "logits"}), encoding="utf-8"
    )
    tokenizer = FakeTokenizer()
    session = FakeSession(lambda feed: np.array([[0.0], [2.0]]))
    scorer = OnnxPairScorer(
        model, max_tokens=8, batch_size=2, session=session, tokenizer=tokenizer
    )
    scores = scorer.score("q", ["p1", "p2"])
    assert np.allclose(scores, [0.5, 1.0 / (1.0 + np.exp(-2.0))])
    assert tokenizer.calls[-1] == [("q", "p1"), ("q", "p2")]
    assert set(session.feeds[0]) == {"input_ids", "attention_mask"}


def test_onnx_pair_scorer_keeps_probabilities_when_marked_sigmoid(tmp_path: Path):
    model = tmp_path / "m2.onnx"
    model.write_bytes(b"onnx")
    (tmp_path / "m2.json").write_text(
        json.dumps({"max_tokens": 8, "output_activation": "sigmoid"}), encoding="utf-8"
    )
    scorer = OnnxPairScorer(
        model,
        session=FakeSession(lambda feed: np.array([[0.2], [0.8]])),
        tokenizer=FakeTokenizer(),
    )
    assert np.allclose(scorer.score("q", ["p1", "p2"]), [0.2, 0.8])


def test_make_scorer_dispatches_onnx(monkeypatch):
    captured = {}

    class DummyScorer:
        def __init__(self, path, max_tokens, batch_size):
            captured.update(path=path, max_tokens=max_tokens, batch_size=batch_size)

    monkeypatch.setattr(rerank, "OnnxPairScorer", DummyScorer)
    scorer = make_scorer("artifacts/current/models/m2.onnx", 128, 16)
    assert isinstance(scorer, DummyScorer)
    assert captured == {
        "path": "artifacts/current/models/m2.onnx",
        "max_tokens": 128,
        "batch_size": 16,
    }


def test_row_10q_config_selects_onnx_and_gguf_artifacts(monkeypatch):
    cfg = load_config(
        ROOT / "configs" / "ablation" / "row_10q_deployed.yaml",
        default=ROOT / "configs" / "default.yaml",
    )
    assert cfg["retrieval"]["dense"].endswith("m1.onnx")
    assert cfg["rerank"]["model"].endswith("m2.onnx")
    assert cfg["answer"]["model"].endswith("m3.gguf")

    captured = {}
    monkeypatch.setattr(
        rerank,
        "make_scorer",
        lambda path, max_tokens, batch_size: captured.update(
            path=path, max_tokens=max_tokens, batch_size=batch_size
        )
        or rerank.OverlapScorer(),
    )
    make_m2(Store([], []), cfg, "m2_time")
    assert captured["path"] == "artifacts/current/models/m2.onnx"

    answerer = make_m3(Store([], []), cfg)
    assert isinstance(answerer, M3Answerer)
    assert isinstance(answerer.generator, LlamaServerClient)


def test_export_onnx_flow_with_mocked_writers(tmp_path: Path):
    m1_ckpt, m2_ckpt = tmp_path / "m1_ckpt", tmp_path / "m2_ckpt"
    m1_ckpt.mkdir()
    m2_ckpt.mkdir()
    out_dir = tmp_path / "models"

    def m1_writer(checkpoint, fp32_path, out_path):
        fp32_path.write_bytes(b"fp32-m1")
        out_path.with_name(out_path.stem + ".tokenizer.json").write_text("{}", encoding="utf-8")
        return {"kind": "dense_encoder", "query_prefix": "Q: ", "max_length": 32}

    def m2_writer(checkpoint, fp32_path, out_path, max_tokens):
        fp32_path.write_bytes(b"fp32-m2")
        out_path.with_name(out_path.stem + ".tokenizer.json").write_text("{}", encoding="utf-8")
        return {"kind": "reranker", "max_tokens": max_tokens, "output_activation": "sigmoid"}

    def fake_quantizer(src, dst):
        dst.write_bytes(src.read_bytes() + b":int8")

    records = export_onnx.export_all(
        m1_ckpt,
        m2_ckpt,
        out_dir,
        max_tokens=64,
        m1_writer=m1_writer,
        m2_writer=m2_writer,
        quantizer=fake_quantizer,
    )
    assert (out_dir / "m1.onnx").read_bytes() == b"fp32-m1:int8"
    assert (out_dir / "m2.onnx").read_bytes() == b"fp32-m2:int8"
    m1_meta = json.loads((out_dir / "m1.json").read_text(encoding="utf-8"))
    assert m1_meta["source_sha256"] == checkpoint_fingerprint(str(m1_ckpt))
    m2_meta = json.loads((out_dir / "m2.json").read_text(encoding="utf-8"))
    assert m1_meta["format"] == "onnx_int8" and m1_meta["query_prefix"] == "Q: "
    assert m2_meta["format"] == "onnx_int8" and m2_meta["max_tokens"] == 64
    assert records["m1"]["sha256"] == file_sha256(out_dir / "m1.onnx")
    assert m2_meta["sha256"] == file_sha256(out_dir / "m2.onnx")


def test_export_onnx_cli_defaults_and_missing_checkpoint(tmp_path: Path, monkeypatch):
    captured = {}

    def fake_export_all(m1, m2, out_dir, **kwargs):
        captured.update(m1=m1, m2=m2, out_dir=out_dir, kwargs=kwargs)
        return {"m1": {"path": "m1.onnx"}, "m2": {"path": "m2.onnx"}}

    monkeypatch.setattr(export_onnx, "export_all", fake_export_all)
    assert export_onnx.main(["--seed", "13", "--out-dir", str(tmp_path)]) == 0
    assert captured["m1"] == "checkpoints/m1/seed13"
    assert captured["m2"] == "checkpoints/m2_time/seed13"
    assert Path(captured["out_dir"]) == tmp_path

    monkeypatch.undo()
    with pytest.raises(FileNotFoundError):
        export_onnx.export_all(tmp_path / "missing", tmp_path / "missing2", tmp_path / "out")
    assert export_onnx.main(["--m1", str(tmp_path / "missing"), "--m2", str(tmp_path)]) == 1


def test_export_onnx_quantizer_without_output_fails(tmp_path: Path):
    src = tmp_path / "float.onnx"
    src.write_bytes(b"float")
    with pytest.raises(RuntimeError, match="produced no file"):
        export_onnx.quantize_int8(src, tmp_path / "int8.onnx", quantizer=lambda _s, _d: None)


def test_int8_export_keeps_weights_in_the_reduced_range(tmp_path: Path, monkeypatch):
    seen = {}

    def quantize_dynamic(*, model_output, **options):
        seen.update(options)
        Path(model_output).write_bytes(b"int8")

    fake = types.SimpleNamespace(
        QuantType=types.SimpleNamespace(QInt8="QInt8"), quantize_dynamic=quantize_dynamic
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(quantization=fake))
    monkeypatch.setitem(sys.modules, "onnxruntime.quantization", fake)
    export_onnx.quantize_int8(tmp_path / "float.onnx", tmp_path / "int8.onnx")
    assert seen["reduce_range"] is True and seen["weight_type"] == "QInt8"


def test_quantize_resolves_llama_cpp_tools_and_builds_commands(tmp_path: Path):
    llama = tmp_path / "llama.cpp"
    (llama / "build" / "bin").mkdir(parents=True)
    converter = llama / "convert_hf_to_gguf.py"
    converter.write_text("# fake\n", encoding="utf-8")
    exe = "llama-quantize.exe" if os.name == "nt" else "llama-quantize"
    quantizer_bin = llama / "build" / "bin" / exe
    quantizer_bin.write_text("fake\n", encoding="utf-8")
    merged = tmp_path / "merged"
    merged.mkdir()
    (merged / "config.json").write_text("{}", encoding="utf-8")
    float_gguf = tmp_path / "work" / "m3.f16.gguf"
    out_gguf = tmp_path / "models" / "m3.gguf"
    commands = []

    def fake_run(cmd, check=False, **kwargs):
        commands.append((cmd, check))
        if "--outfile" in cmd:
            Path(cmd[cmd.index("--outfile") + 1]).write_bytes(b"GGUF-f16")
        else:
            Path(cmd[2]).write_bytes(b"GGUF-q4")
        return None

    assert quantize.find_convert_script(llama) == converter
    assert quantize.find_quantize_bin(llama) == quantizer_bin
    quantize.convert_to_gguf(merged, float_gguf, llama, run=fake_run)
    quantize.quantize_gguf(
        float_gguf, out_gguf, "Q4_K_M", llama, quantize_bin=quantizer_bin, run=fake_run
    )
    assert commands[0][0] == [
        sys.executable,
        str(converter),
        str(merged),
        "--outfile",
        str(float_gguf),
        "--outtype",
        "f16",
    ]
    assert commands[1][0] == [str(quantizer_bin), str(float_gguf), str(out_gguf), "Q4_K_M"]
    assert all(check for _, check in commands)
    assert out_gguf.read_bytes() == b"GGUF-q4"

    with pytest.raises(FileNotFoundError):
        quantize.find_convert_script(tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        quantize.find_quantize_bin(tmp_path / "missing")


def test_build_m3_gguf_merges_quantises_and_writes_sidecar(tmp_path: Path, monkeypatch):
    out = tmp_path / "artifacts" / "models" / "m3.gguf"
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    seen = {}

    def fake_merge(base, adapter_path, out_dir):
        seen["merge"] = (base, adapter_path, Path(out_dir))
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        (target / "config.json").write_text("{}", encoding="utf-8")
        return target

    def fake_convert(merged_dir, float_gguf, llama_dir, *, converter=None, outtype="f16", run=None):
        seen["convert"] = (Path(merged_dir), Path(float_gguf), outtype)
        Path(float_gguf).write_bytes(b"GGUF-f16")
        return Path(float_gguf)

    def fake_quantize(float_gguf, out_gguf, quant_type, llama_dir, *, quantize_bin=None, run=None):
        seen["quantize"] = (Path(float_gguf), Path(out_gguf), quant_type)
        Path(out_gguf).parent.mkdir(parents=True, exist_ok=True)
        Path(out_gguf).write_bytes(b"GGUF-q4-k-m")
        return Path(out_gguf)

    monkeypatch.setattr(quantize, "merge_lora", fake_merge)
    monkeypatch.setattr(quantize, "convert_to_gguf", fake_convert)
    monkeypatch.setattr(quantize, "quantize_gguf", fake_quantize)
    meta = quantize.build_m3_gguf(
        out, base="Qwen/base", adapter=adapter, llama_cpp_dir="llama.cpp"
    )
    assert seen["merge"][0] == "Qwen/base"
    assert seen["merge"][1] == str(adapter)
    assert seen["convert"][2] == "f16"
    assert seen["quantize"][2] == "Q4_K_M"
    assert out.read_bytes() == b"GGUF-q4-k-m"
    assert meta["format"] == "Q4_K_M" and meta["size_bytes"] == len(b"GGUF-q4-k-m")
    sidecar = json.loads((out.with_name("m3.json")).read_text(encoding="utf-8"))
    assert sidecar["sha256"] == meta["sha256"] == file_sha256(out)


def test_quantize_cli_accepts_existing_merged_model(tmp_path: Path, monkeypatch):
    merged = tmp_path / "merged"
    merged.mkdir()
    out = tmp_path / "models" / "m3.gguf"

    def fake_merge(*args, **kwargs):
        raise AssertionError("merge_lora must not run when --merged is given")

    def fake_convert(merged_dir, float_gguf, llama_dir, **kwargs):
        Path(float_gguf).write_bytes(b"f16")
        return Path(float_gguf)

    def fake_quantize(float_gguf, out_gguf, quant_type, llama_dir, **kwargs):
        Path(out_gguf).parent.mkdir(parents=True, exist_ok=True)
        Path(out_gguf).write_bytes(b"q4")
        return Path(out_gguf)

    monkeypatch.setattr(quantize, "merge_lora", fake_merge)
    monkeypatch.setattr(quantize, "convert_to_gguf", fake_convert)
    monkeypatch.setattr(quantize, "quantize_gguf", fake_quantize)
    rc = quantize.main(
        [
            "--config",
            str(ROOT / "configs" / "default.yaml"),
            "--base",
            "Qwen/base",
            "--merged",
            str(merged),
            "--out",
            str(out),
            "--llama-cpp-dir",
            "llama.cpp",
        ]
    )
    assert rc == 0 and out.read_bytes() == b"q4"
    with pytest.raises(ValueError, match="adapter"):
        quantize.build_m3_gguf(out, base="Qwen/base")


class FakeResponse:
    def __init__(self, lines: list[bytes]) -> None:
        self.lines = lines
        self.closed = False

    def __iter__(self):
        return iter(self.lines)

    def close(self) -> None:
        self.closed = True


def test_llm_client_streams_and_generates_chat_completions():
    requests = []
    responses = [
        FakeResponse(
            [
                b'data: {"choices":[{"delta":{"content":"The "}}]}\n',
                b"\n",
                b'data: {"choices":[{"delta":{"content":"garage [1]"}}]}\n',
                b"data: [DONE]\n",
            ]
        ),
        FakeResponse(
            [
                b'data: {"choices":[{"delta":{"content":"Budget [1]"}}]}\n',
                b"data: [DONE]\n",
            ]
        ),
    ]

    def opener(request, timeout):
        requests.append((request, timeout))
        return responses.pop(0)

    client = LlamaServerClient("http://llm:8080/", timeout=30, model="m3", opener=opener)
    batch = [
        [{"role": "user", "content": "when?"}],
        [{"role": "user", "content": "how much?"}],
    ]
    assert client.generate(batch, 12) == ["The garage [1]", "Budget [1]"]
    request, timeout = requests[0]
    assert request.full_url == "http://llm:8080/v1/chat/completions"
    assert request.get_method() == "POST"
    assert timeout == 30.0
    payload = json.loads(request.data.decode("utf-8"))
    assert payload["messages"] == batch[0]
    assert payload["max_tokens"] == 12
    assert payload["stream"] is True and payload["temperature"] == 0.0
    assert payload["model"] == "m3"

    responses.insert(
        0,
        FakeResponse(
            [
                b'data: {"choices":[{"delta":{"content":"A"}}]}\n',
                b'data: {"choices":[{"delta":{"content":"B"}}]}\n',
                b"data: [DONE]\n",
            ]
        ),
    )
    assert list(client.stream(batch[0], 5)) == ["A", "B"]


def test_llm_client_native_completion_and_errors(monkeypatch):
    requests = []

    def opener(request, timeout):
        requests.append(request)
        return FakeResponse(
            [
                b'data: {"content":"Hello"}\n',
                b'data: {"content":" world","stop":true}\n',
                b"data: [DONE]\n",
            ]
        )

    client = LlamaServerClient("http://llm:8080", opener=opener)
    assert client.complete("Prompt", 5) == "Hello world"
    assert requests[0].full_url == "http://llm:8080/completion"
    payload = json.loads(requests[0].data.decode("utf-8"))
    assert payload["prompt"] == "Prompt" and payload["n_predict"] == 5 and payload["stream"] is True

    def failing_opener(request, timeout):
        raise urllib.error.URLError("down")

    with pytest.raises(LLMError, match="unreachable"):
        LlamaServerClient("http://llm:9", opener=failing_opener).generate(
            [[{"role": "user", "content": "x"}]], 3
        )

    monkeypatch.setenv("ORGMEMORY_LLM_URL", "http://example:9000/")
    assert LlamaServerClient().base_url == "http://example:9000"
    monkeypatch.delenv("ORGMEMORY_LLM_URL", raising=False)
    assert LlamaServerClient().base_url == "http://llm:8080"


def test_llama_client_plugs_into_m3_answerer():
    t = datetime(2001, 4, 2, tzinfo=timezone.utc)

    class FakeStore:
        chunks = [
            Chunk(
                "a:0",
                "a",
                "2001-04-01 | kim@enron.com | Garage\nThe new garage opens in April near the tower.",
            )
        ]

    def opener(request, timeout):
        return FakeResponse(
            [
                b'data: {"choices":[{"delta":{"content":"The garage opens in April. [1]"}}]}\n',
                b"data: [DONE]\n",
            ]
        )

    client = LlamaServerClient("http://llm:8080", opener=opener)
    cand = Candidate("a", "a:0", t, "g", scores={"m2": 1.0})
    plan = QueryPlan("When does the garage open?", t, TimeWindow(t, t), "current", False)
    answer = M3Answerer(FakeStore(), client, tau_cite=0.3).answer(
        plan, Resolution(None, cand, False), [cand]
    )
    assert answer.found
    assert answer.sentences == [("The garage opens in April.", ("a",))]
