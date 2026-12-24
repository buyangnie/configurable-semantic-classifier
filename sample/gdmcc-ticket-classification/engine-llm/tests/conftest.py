import copy
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from engine_llm.rules import load_rules

LABEL_SPECS = [
    ("甲类异常", "业务甲", "specific"),
    ("乙类办理", "业务乙", "specific"),
    ("其他乙项", "业务乙", "specific"),
    ("others", "兜底类", "fallback"),
]


@pytest.fixture
def rules_doc():
    options = []
    label_meta = {}
    for name, level1, label_type in LABEL_SPECS:
        options.append(
            {
                "id": name,
                "name": name,
                "definition": f"{name}的定义文本",
                "include": [f"{name}纳入条件甲"],
                "exclude": [f"{name}排除条件乙"],
                "samples": [f"{name}样例丙"],
            }
        )
        label_meta[name] = {"level1": level1, "type": label_type}
    return {
        "intent": {
            "instructions": "你是合成工单分类器。",
            "global_rules": [
                {
                    "id": "G01",
                    "title": "正文优先",
                    "text": "全局规则正文示例甲",
                    "examples": ["全局示例句甲"],
                },
                {
                    "id": "G02",
                    "title": "单标签",
                    "text": "只选一个标签。",
                },
            ],
            "options": options,
        },
        "label_meta": label_meta,
        "redirect_label": "redirect_to_human",
    }


@pytest.fixture
def rules(rules_doc):
    return load_rules(rules_doc)


def write_dataset_file(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def make_rows(count=12):
    rows = []
    for i in range(count):
        _, level1, _ = LABEL_SPECS[i % len(LABEL_SPECS)]
        level2 = LABEL_SPECS[i % len(LABEL_SPECS)][0]
        rows.append(
            {
                "id": f"CASE-{i:03d}",
                "input": {
                    "title": f"标题{i:02d}",
                    "description": f"描述正文{i:02d}",
                    "extra_note": "CANARY_INPUT_EXTRA_5544",
                },
                "label": {"level1": level1, "level2": level2},
                "metadata": {
                    "dispatch_category": "CANARY_META_DISPATCH_7788",
                    "channel": "CANARY_CHANNEL_9911",
                },
            }
        )
    return rows


@pytest.fixture
def dataset_dir(tmp_path):
    rows = make_rows(12)
    for split in ("train", "val", "test"):
        write_dataset_file(tmp_path / f"{split}.jsonl", rows)
    return tmp_path


@pytest.fixture
def rules_file(tmp_path, rules_doc):
    path = tmp_path / "rules.json"
    path.write_text(json.dumps(rules_doc, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture
def models_file(tmp_path):
    doc = {
        "local": {
            "backend": "ollama",
            "base_url": "http://127.0.0.1:11434",
            "model": "synthetic-gen",
            "temperature": 0,
            "num_predict": 64,
            "format": "json",
            "timeout": 10,
        }
    }
    path = tmp_path / "models.json"
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture
def http_server():
    class ServerState:
        def __init__(self):
            self.requests = []
            self.responder = None

    state = ServerState()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            record = {
                "path": self.path,
                "headers": dict(self.headers),
                "raw": raw,
            }
            try:
                record["json"] = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                record["json"] = None
            state.requests.append(record)
            index = len(state.requests) - 1
            if state.responder is not None:
                status, payload = state.responder(record, index)
            else:
                status, payload = (
                    200,
                    {
                        "message": {"content": '{"labels": ["甲类异常", "others"]}'},
                        "model": "mock-gen",
                        "prompt_eval_count": 100,
                        "eval_count": 10,
                        "done": True,
                    },
                )
            if isinstance(payload, bytes):
                body = payload
            elif isinstance(payload, str):
                body = payload.encode("utf-8")
            else:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    state.base_url = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        yield state
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@pytest.fixture
def mutable_rules_doc(rules_doc):
    return copy.deepcopy(rules_doc)
