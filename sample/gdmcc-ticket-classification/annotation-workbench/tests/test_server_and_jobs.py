import io
import json
import threading
import time
import urllib.error
import urllib.request

import pytest
from openpyxl import load_workbook

from annotation_workbench.engine import BatchJobRunner, EngineService
from annotation_workbench.server import create_server
from annotation_workbench.store import WorkbenchStore


def _http(url, method="GET", payload=None):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            ctype = resp.headers.get("Content-Type", "")
            raw = resp.read()
            return resp.status, ctype, json.loads(raw) if "json" in ctype else raw
    except urllib.error.HTTPError as exc:
        return exc.code, "application/json", json.loads(exc.read().decode("utf-8"))


@pytest.fixture
def live_server(tmp_path, toy_data):
    tickets, taxonomy = toy_data

    def fake_predict(ticket):
        if ticket["id"] == "T3":
            raise RuntimeError("simulated model failure")
        return {
            "choice_level2": "A1",
            "choice_level1": "A",
            "ranked_labels": ["A1", "B1", "A2"],
            "model": "fake-model",
            "model_call_ms": 42.0,
            "attempts": 1,
        }

    store = WorkbenchStore(tmp_path / "srv.db", tickets, taxonomy)
    paths = tmp_path / "dummy"
    engine = EngineService(paths, paths, store, custom_predict=fake_predict)
    jobs = BatchJobRunner(engine)
    server = create_server("127.0.0.1", 0, store, engine, jobs, {"total_tickets": 4})
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    yield base, store, jobs
    server.shutdown()
    server.server_close()


def test_http_end_to_end(live_server):
    base, store, _ = live_server
    code, ctype, html = _http(base + "/")
    assert code == 200 and "工单标注工作台".encode() in html

    code, _, boot = _http(base + "/api/bootstrap")
    assert code == 200 and boot["taxonomy"]["level1_list"] == ["A", "B"]

    code, _, listing = _http(base + "/api/tickets?page=1&page_size=2")
    assert code == 200 and listing["total"] == 4 and len(listing["items"]) == 2

    code, _, detail = _http(base + "/api/tickets/T1?base=ai_only")
    assert code == 200 and detail["ticket"]["id"] == "T1"
    assert detail["neighbors"]["next_id"] == "T2"

    code, _, res = _http(base + "/api/tickets/T1/annotate", "POST", {"level2": "B1", "base": "ai_only"})
    assert code == 200 and res["ticket"]["human"]["level1"] == "B"

    code, _, body = _http(base + "/api/tickets/T1/annotate", "POST", {"level2": "bad"})
    assert code == 400 and "error" in body

    code, body, _ = _http(base + "/api/tickets/NOPE", "GET")
    assert code == 404

    # Start async batch via API
    code, _, job = _http(base + "/api/predict", "POST", {"ticket_ids": ["T1", "T3"], "concurrency": 2})
    assert code == 200
    deadline = time.time() + 5
    while time.time() < deadline:
        _, _, st = _http(base + "/api/jobs/status")
        if not st["running"]:
            break
        time.sleep(0.05)
    assert st["running"] is False and st["completed"] == 1 and st["failed"] == 1
    assert store.get_ticket("T1")["pred"]["status"] == "ok"
    assert store.get_ticket("T3")["pred"]["status"] == "error"

    code, ctype, blob = _http(base + "/api/export")
    assert code == 200 and "spreadsheetml" in ctype
    wb = load_workbook(io.BytesIO(blob))
    assert wb.active.max_row == 5

    code, _, imp = _http(base + "/api/import-predictions", "POST", {
        "text": '{"id": "T2", "choice_level2": "B1", "ranked_labels": ["B1", "A2"]}',
    })
    assert code == 200 and imp["imported"] == 1
    assert store.get_ticket("T2")["pred"]["choice_level2"] == "B1"


def test_job_pause_resume_cancel(toy_data, tmp_path):
    tickets, taxonomy = toy_data
    tickets = tickets * 3  # 12 tickets
    for i, t in enumerate(tickets):
        t["id"] = f"ID{i}"

    release = threading.Event()
    calls = []

    def slow_predict(ticket):
        calls.append(ticket["id"])
        release.wait(timeout=2)
        return {"choice_level2": "A1", "choice_level1": "A", "ranked_labels": ["A1"]}

    store = WorkbenchStore(tmp_path / "q.db", tickets, taxonomy)
    engine = EngineService(tmp_path / "r", tmp_path / "m", store, custom_predict=slow_predict)
    jobs = BatchJobRunner(engine)

    jobs.start([f"ID{i}" for i in range(12)], concurrency=2)
    time.sleep(0.1)
    jobs.pause()
    release.set()
    time.sleep(0.15)
    st = jobs.status()
    assert st["paused"] is True
    done_snapshot = st["processed"]
    time.sleep(0.15)
    assert jobs.status()["processed"] == done_snapshot

    jobs.resume()
    jobs.cancel()
    deadline = time.time() + 3
    while jobs.status()["running"] and time.time() < deadline:
        time.sleep(0.05)
    final = jobs.status()
    assert final["running"] is False
    assert final["processed"] < 12
