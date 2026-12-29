"""Export the fixed Top-5 classifier and a curated demo for GitHub Pages."""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT.parents[1] / "src", ROOT, ROOT / "engine-llm/src"):
    sys.path.insert(0, str(directory))

from playground.backend.service import Playground  # noqa: E402

PAGES = Path(__file__).resolve().parent
FRONTEND = PAGES.parent / "frontend"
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
    return {
        "intents": app.intents,
        "rules": app.rules,
        "examples": [examples[key] for key in PUBLIC_IDS],
        "request": request,
        "retrySuffix": updated[len(original) :],
    }


def build(folder: Path):
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Use an empty output directory")
    folder.mkdir(parents=True, exist_ok=True)
    catalog = export_catalog()
    (folder / "catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (folder / ".nojekyll").touch()
    for name in ("mark.svg", "app.js", "style.css"):
        shutil.copyfile(FRONTEND / name, folder / name)
    shutil.copyfile(PAGES / "pages.js", folder / "pages.js")
    page = (FRONTEND / "index.html").read_text(encoding="utf-8")
    page = page.replace("<html ", "<html data-pages ", 1)
    for name in ("mark.svg", "app.js", "style.css"):
        page = page.replace(f'"/{name}"', f'"./{name}"')
    page = page.replace(
        "<head>",
        """<head>
  <meta name="referrer" content="no-referrer">
  <meta http-equiv="Content-Security-Policy" content="default-src 'self'; connect-src 'self' https://openrouter.ai; form-action 'none'; object-src 'none'; base-uri 'none'; frame-src 'none'">
  <script defer src="./pages.js"></script>""",
    )
    (folder / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
