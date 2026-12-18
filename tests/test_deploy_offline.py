"""Light checks for the #24 offline demo infrastructure: compose, artifacts script and docs."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "fetch_artifacts.py"


def _load_fetch_module():
    spec = importlib.util.spec_from_file_location("fetch_artifacts", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_artifacts(directory: Path) -> Path:
    files = {
        "manifest.json": json.dumps({"version": "test", "models": ["m1", "m2", "m3"]}).encode(),
        "models/m1.onnx": b"m1-test-bytes",
        "models/m2.onnx": b"m2-test-bytes",
        "models/m3.gguf": b"GGUF-test-bytes",
        "models/extra.txt": b"extra-checksummed-file",
    }
    lines = []
    for relative, content in files.items():
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        lines.append(f"{hashlib.sha256(content).hexdigest()}  {relative}")
    (directory / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return directory


def test_compose_defines_llm_and_api_services():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert set(services) == {"llm", "api"}

    llm = services["llm"]
    assert llm["image"] == "ghcr.io/ggml-org/llama.cpp:server"
    command = [str(part) for part in llm["command"]]
    assert "--model" in command and "/models/current/models/m3.gguf" in command
    assert "--port" in command and "8080" in command
    assert "8080:8080" in [str(port) for port in llm["ports"]]
    assert "./artifacts:/models:ro" in llm["volumes"]

    api = services["api"]
    assert api["build"]["context"] == "." and api["build"]["dockerfile"] == "Dockerfile"
    env = api["environment"]
    assert env["ORGMEMORY_CONFIG"] == "configs/ablation/row_10q_deployed.yaml"
    assert env["ORGMEMORY_LLM_URL"] == "http://llm:8080"
    assert "8000:8000" in [str(port) for port in api["ports"]]
    assert "./artifacts:/app/artifacts:ro" in api["volumes"]
    assert "./data:/app/data:ro" in api["volumes"]
    assert "llm" in api["depends_on"]


def test_dockerfile_includes_configs_for_the_compose_config():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY configs ./configs" in dockerfile


def test_makefile_artifacts_target_uses_the_checksum_script():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "artifacts:" in makefile
    assert "scripts/fetch_artifacts.py" in makefile
    assert "ARTIFACTS_URL" in makefile


def test_verify_artifacts_accepts_a_valid_directory_with_extra_files(tmp_path):
    fetch = _load_fetch_module()
    root = make_artifacts(tmp_path / "current")
    checksums = fetch.verify_artifacts(root)
    assert set(fetch.REQUIRED_FILES) <= set(checksums)
    assert "models/extra.txt" in checksums


def test_verify_artifacts_rejects_tampering_and_missing_required_files(tmp_path):
    fetch = _load_fetch_module()
    root = make_artifacts(tmp_path / "current")
    (root / "models" / "m3.gguf").write_bytes(b"tampered")
    with pytest.raises(fetch.ArtifactError, match="checksum mismatch"):
        fetch.verify_artifacts(root)

    missing = make_artifacts(tmp_path / "missing")
    (missing / "models" / "m1.onnx").unlink()
    with pytest.raises(fetch.ArtifactError, match="missing required artifact files"):
        fetch.verify_artifacts(missing)


def test_parse_sha256sums_rejects_path_traversal(tmp_path):
    fetch = _load_fetch_module()
    root = make_artifacts(tmp_path / "current")
    (root / "SHA256SUMS").write_text(f"{'0' * 64}  ../outside.onnx\n", encoding="utf-8")
    with pytest.raises(fetch.ArtifactError, match="unsafe path"):
        fetch.verify_artifacts(root)


def test_fetch_artifacts_copies_from_local_directory_and_file_url(tmp_path):
    fetch = _load_fetch_module()
    source = make_artifacts(tmp_path / "bundle")
    target = tmp_path / "artifacts" / "current"
    checksums = fetch.fetch_artifacts(str(source), target)
    assert (target / "models" / "m1.onnx").read_bytes() == b"m1-test-bytes"
    assert fetch.verify_artifacts(target) == checksums

    url_target = tmp_path / "from-url"
    url_checksums = fetch.fetch_artifacts(source.as_uri(), url_target)
    assert fetch.verify_artifacts(url_target) == url_checksums


def test_fetch_artifacts_rejects_a_corrupt_source_before_replacing_target(tmp_path):
    fetch = _load_fetch_module()
    source = make_artifacts(tmp_path / "bundle")
    (source / "models" / "m2.onnx").write_bytes(b"corrupt")
    target = tmp_path / "target"
    with pytest.raises(fetch.ArtifactError, match="checksum mismatch"):
        fetch.fetch_artifacts(str(source), target)
    assert not (target / "models" / "m1.onnx").exists()


def test_cli_verifies_offline_and_returns_non_zero_on_mismatch(tmp_path):
    root = make_artifacts(tmp_path / "current")
    ok = subprocess.run(
        [sys.executable, str(SCRIPT), "--dir", str(root), "--offline"],
        capture_output=True,
        text=True,
    )
    assert ok.returncode == 0 and "OK:" in ok.stdout

    (root / "models" / "m3.gguf").write_bytes(b"changed")
    bad = subprocess.run(
        [sys.executable, str(SCRIPT), "--dir", str(root), "--offline"],
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 1 and "checksum mismatch" in bad.stderr


def test_demo_runbook_covers_three_personas_https_and_video_placeholders():
    text = (ROOT / "src" / "orgmemory" / "deploy" / "demo.md").read_text(encoding="utf-8")
    for expected in ("ceo", "trading_head", "trader", "ELDAR-TRAP-002", "mkcert", "device mode", "[TBD]"):
        assert expected in text


def test_write_manifest_hashes_local_files_and_preserves_metadata(tmp_path):
    fetch = _load_fetch_module()
    root = tmp_path / "current"
    contents = {
        "models/m1.onnx": b"m1-local-bytes",
        "models/m2.onnx": b"m2-local-bytes",
        "models/m3.gguf": b"GGUF-local-bytes",
        "models/m1.json": b'{"format": "onnx"}',
    }
    for relative, content in contents.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    (root / "manifest.json").write_text(
        json.dumps({"version": "test", "models": ["m1", "m2", "m3"]}), encoding="utf-8"
    )

    checksums = fetch.write_manifest(root)
    assert set(fetch.REQUIRED_FILES) <= set(checksums)
    for relative, content in contents.items():
        expected = hashlib.sha256(content).hexdigest()
        assert checksums[relative] == expected
        assert len(expected) == 64
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == "test" and manifest["models"] == ["m1", "m2", "m3"]
    assert manifest["algorithm"] == "sha256"
    assert manifest["files"]["models/m1.onnx"]["sha256"] == hashlib.sha256(
        contents["models/m1.onnx"]
    ).hexdigest()
    assert manifest["files"]["models/m1.onnx"]["bytes"] == len(contents["models/m1.onnx"])
    assert fetch.verify_artifacts(root) == checksums

    lines = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    assert all(len(line.split()[0]) == 64 for line in lines)
    assert "manifest.json" in {line.split(None, 1)[1] for line in lines}


def test_write_manifest_cli_and_missing_file_error(tmp_path):
    fetch = _load_fetch_module()
    root = tmp_path / "current"
    (root / "models").mkdir(parents=True)
    for name in ("m1.onnx", "m2.onnx", "m3.gguf"):
        (root / "models" / name).write_bytes(f"bytes-{name}".encode())
    assert fetch.main(["--dir", str(root), "--write-manifest"]) == 0
    assert (root / "SHA256SUMS").is_file() and (root / "manifest.json").is_file()
    assert fetch.verify_artifacts(root)

    incomplete = tmp_path / "incomplete"
    (incomplete / "models").mkdir(parents=True)
    (incomplete / "models" / "m1.onnx").write_bytes(b"only-one")
    assert fetch.main(["--dir", str(incomplete), "--write-manifest"]) == 1


def test_makefile_wires_manifest_tables_and_pdf_helpers():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "--write-manifest" in makefile
    assert "tables:" in makefile and "scripts/results_to_latex.py" in makefile
    assert "pdfs:" in makefile and "scripts/build_pdfs.py" in makefile


def test_demo_runbook_records_reported_sha256_prefixes_and_manifest_workflow():
    text = (ROOT / "src" / "orgmemory" / "deploy" / "demo.md").read_text(encoding="utf-8")
    for expected in (
        "e0ae56c4",
        "a656f301",
        "4fb8fc16",
        "d019f0",
        "9204c949",
        "--write-manifest",
        "m1.onnx",
        "m2.onnx",
        "m3.gguf",
        "onnx_models.tar",
    ):
        assert expected in text
