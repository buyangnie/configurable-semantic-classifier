"""CLI entry point for annotation-workbench."""

import argparse
import threading
import webbrowser
from pathlib import Path

from .data import MODULE_ROOT, ProjectPaths, load_taxonomy, load_tickets
from .engine import BatchJobRunner, EngineService
from .server import create_server
from .store import WorkbenchStore


def main(argv: list[str] | None = None) -> int:
    defaults = ProjectPaths()
    parser = argparse.ArgumentParser(description="启动 GDMCC 工单标注工作台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="启动时不自动打开浏览器")
    parser.add_argument("--db", type=Path, default=MODULE_ROOT / "runtime" / "workbench.db")
    parser.add_argument("--excel", type=Path, default=defaults.excel_path)
    parser.add_argument("--test-jsonl", type=Path, default=defaults.test_jsonl_path)
    parser.add_argument("--rules", type=Path, default=defaults.rules_path)
    parser.add_argument("--models", type=Path, default=defaults.models_path)
    args = parser.parse_args(argv)

    tickets = load_tickets(args.excel, args.test_jsonl)
    taxonomy = load_taxonomy(args.rules)
    store = WorkbenchStore(args.db, tickets, taxonomy)
    engine = EngineService(args.rules, args.models, store)
    jobs = BatchJobRunner(engine)
    paths_meta = {
        "excel": str(args.excel),
        "test_jsonl": str(args.test_jsonl),
        "rules": str(args.rules),
        "models": str(args.models),
        "db": str(args.db),
        "total_tickets": len(tickets),
    }
    server = create_server(args.host, args.port, store, engine, jobs, paths_meta)
    url = f"http://{args.host}:{server.server_address[1]}/"
    print(f"annotation-workbench 已启动: {url}")
    print(f"已加载 test 工单 {len(tickets)} 条 | 数据源: {args.excel}")
    print(f"SQLite 存储: {args.db}")

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在停止服务…")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
