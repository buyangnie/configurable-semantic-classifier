"""The public assets and the private Cloudflare entrypoint are built separately."""

import json

import pytest
from playground.backend.service import Playground
from playground.cloudflare.build import build


def test_static_build_matches_model_request_and_never_copies_server_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "publisher-key-not-for-visitors")
    root = tmp_path / "worker"
    build(root)
    assert {p.name for p in root.iterdir()} == {"worker.mjs", "wrangler.toml", "public"}
    assert all("publisher-key-not-for-visitors" not in p.read_text() for p in root.glob("*.*"))
    folder = root / "public"
    assert {p.name for p in folder.iterdir()} == {
        "index.html",
        "style.css",
        "mark.svg",
        "app.js",
        "catalog.json",
        "_headers",
    }
    assert all("publisher-key-not-for-visitors" not in p.read_text() for p in folder.iterdir())
    catalog = json.loads((folder / "catalog.json").read_text())
    assert catalog["models"] == ["qwen/qwen3.6-27b", "qwen/qwen3.5-9b"]
    assert len(catalog["rules"]) == 91
    assert len(catalog["examples"]) == 24
    assert "demo" not in catalog and "ready" not in catalog
    actual = Playground()
    payload = catalog["request"]
    assert payload["messages"][1]["content"] == ""
    payload["messages"][1]["content"] = "My remaining data?"
    assert payload == actual.engine.request("My remaining data?")
    payload["messages"][0]["content"] += catalog["retrySuffix"]
    assert payload == actual.engine.retry_request(actual.engine.request("My remaining data?"))
    assert not (folder / "data").exists()
    assert "data-public" in (folder / "index.html").read_text()
    assert "connect-src 'self'" in (folder / "_headers").read_text()
    for f in folder.iterdir():
        text = f.read_text()
        assert "https://openrouter.ai" not in text
        assert "sessionStorage" not in text and "localStorage" not in text
        assert "Bearer " not in text
        assert "连接 OpenRouter" not in text


def test_build_rejects_existing_nonempty_publish_folder(tmp_path):
    (tmp_path / "work").touch()
    with pytest.raises(FileExistsError):
        build(tmp_path)
