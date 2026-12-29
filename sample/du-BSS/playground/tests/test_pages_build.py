"""Public Pages artifacts contain only the browser runtime and curated inputs."""

import json

import pytest
from playground.backend.service import Playground
from playground.pages.build import build


def test_static_build_matches_model_request_and_never_copies_server_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "publisher-key-not-for-visitors")
    folder = tmp_path / "public"
    build(folder)
    assert {p.name for p in folder.iterdir()} == {
        "index.html",
        "style.css",
        "mark.svg",
        "app.js",
        "pages.js",
        "catalog.json",
        ".nojekyll",
    }
    assert all("publisher-key-not-for-visitors" not in p.read_text() for p in folder.iterdir())
    catalog = json.loads((folder / "catalog.json").read_text())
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
    assert 'src="/' not in (folder / "index.html").read_text()


def test_build_rejects_existing_nonempty_publish_folder(tmp_path):
    (tmp_path / "work").touch()
    with pytest.raises(FileExistsError):
        build(tmp_path)
