"""Start with python sample/du-BSS/playground [--ask-key] [--demo]."""

import argparse
import os
import sys
from getpass import getpass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT.parents[1] / "src", ROOT, ROOT / "engine-llm/src"):
    sys.path.insert(0, str(directory))

from playground.backend.server import make_server  # noqa: E402
from playground.backend.service import Playground  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ask-key", action="store_true", help="read an API key without echo")
    parser.add_argument("--demo", action="store_true", help="run one paid example on startup")
    args = parser.parse_args()
    if args.ask_key:
        os.environ["OPENROUTER_API_KEY"] = getpass("OpenRouter API key: ").strip()
    app = Playground()
    if args.demo and not app.info()["ready"]:
        parser.error("Set OPENROUTER_API_KEY or pass --ask-key")
    demo = {}
    with make_server(app, args.port, demo=demo) as server:
        if args.demo:
            example = next(c for c in app.examples if c["id"] == "S46")
            print("Loading a live Qwen3.6 example (UAT S46)…", flush=True)
            data = app.classify(example["text"])
            if data["ranking"]:
                demo.update(id=example["id"], result=data)
            else:
                print("Demo failed, starting with an empty input.", flush=True)
        print(f"du-BSS Playground · http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
