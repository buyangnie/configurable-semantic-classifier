"""Export the fixed Top-5 classifier and a curated demo for one Cloudflare Worker."""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT.parents[1] / "src", ROOT, ROOT / "engine-llm/src"):
    sys.path.insert(0, str(directory))

from playground.backend.service import Playground  # noqa: E402

CLOUDFLARE = Path(__file__).resolve().parent
FRONTEND = CLOUDFLARE.parent / "frontend"
PUBLIC_IDS = (
    "S46 S51 S132 S136 S168 S18 S19 S20 S21 S170 S202 S214 "
    "C01 C02 C03 C04 C05 C07 C08 C09 C10 C12 C13 C20"
).split()


def export_catalog():
    # Never serialize the host's configuration, credentials, or a recorded call.
    app = Playground()
    examples = {c["id"]: c for c in app.examples}
    request = app.engine.request("placeholder")
    request["messages"][1]["content"] = ""
    retry = app.engine.retry_request(request)
    original = request["messages"][0]["content"]
    updated = retry["messages"][0]["content"]
    retry["messages"][0]["content"] = original
    if retry != request or not updated.startswith(original):
        raise ValueError("Review the static retry template before publishing")
    for model, engine in app.engines.items():
        payload = engine.request("placeholder")
        payload["messages"][1]["content"] = ""
        if payload != {**request, "model": model} or engine.retry_request(payload) != {
            **app.engine.retry_request(request),
            "model": model,
        }:
            raise ValueError("Review differing model templates before publishing")
    return {
        "models": list(app.engines),
        "intents": app.intents,
        "rules": app.rules,
        "examples": [examples[key] for key in PUBLIC_IDS],
        "request": request,
        "retrySuffix": updated[len(original) :],
    }


def build(folder: Path):
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Use an empty output directory")
    public = folder / "public"
    public.mkdir(parents=True, exist_ok=True)
    (public / "catalog.json").write_text(
        json.dumps(export_catalog(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for name in ("mark.svg", "app.js", "style.css"):
        shutil.copyfile(FRONTEND / name, public / name)
    page = (FRONTEND / "index.html").read_text(encoding="utf-8")
    page = page.replace("<html ", "<html data-public ", 1)
    (public / "index.html").write_text(page, encoding="utf-8")
    shutil.copyfile(CLOUDFLARE / "_headers", public / "_headers")
    for name in ("worker.mjs", "wrangler.toml"):
        shutil.copyfile(CLOUDFLARE / name, folder / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
