"""SQLite-backed store with an in-memory read model for fast filtering and metrics."""

import io
import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.utils import get_column_letter

BASE_MODES = ("human_first", "ai_only", "human_only")
FILTERS = (
    "all",
    "top1_mismatch",
    "top5_mismatch",
    "top10_mismatch",
    "unpredicted",
    "human_labeled",
    "human_changed",
    "failed",
)


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean_cell(value: object) -> object:
    if isinstance(value, str):
        return ILLEGAL_CHARACTERS_RE.sub("", value)
    return value


class WorkbenchStore:
    def __init__(self, db_path: Path | str, tickets: list[dict], taxonomy: dict):
        self.db_path = str(db_path)
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.taxonomy = taxonomy
        self.level_map = taxonomy["level_map"]
        self.known_labels = set(taxonomy["level2_labels"])
        self.tickets = {t["id"]: t for t in tickets}
        self.order = [t["id"] for t in tickets]
        self.seq_of = {cid: i + 1 for i, cid in enumerate(self.order)}
        self._lock = threading.RLock()
        self._predictions: dict[str, dict] = {}
        self._annotations: dict[str, dict] = {}
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    ticket_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    choice_level2 TEXT,
                    choice_level1 TEXT,
                    ranked_json TEXT NOT NULL DEFAULT '[]',
                    model TEXT,
                    model_call_ms REAL,
                    attempts INTEGER,
                    error TEXT,
                    predicted_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS annotations (
                    ticket_id TEXT PRIMARY KEY,
                    level1 TEXT NOT NULL,
                    level2 TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            for row in conn.execute("SELECT * FROM predictions"):
                self._predictions[row["ticket_id"]] = self._row_to_pred(row)
            for row in conn.execute("SELECT * FROM annotations"):
                self._annotations[row["ticket_id"]] = {
                    "level1": row["level1"],
                    "level2": row["level2"],
                    "updated_at": row["updated_at"],
                }

    @staticmethod
    def _row_to_pred(row: sqlite3.Row) -> dict:
        return {
            "status": row["status"],
            "choice_level2": row["choice_level2"],
            "choice_level1": row["choice_level1"],
            "ranked": json.loads(row["ranked_json"] or "[]"),
            "model": row["model"],
            "model_call_ms": row["model_call_ms"],
            "attempts": row["attempts"],
            "error": row["error"],
            "predicted_at": row["predicted_at"],
        }

    def _target(self, cid: str, base: str) -> tuple[str, str] | None:
        t = self.tickets[cid]
        ann = self._annotations.get(cid)
        if base == "ai_only":
            return (t["ai_level1"], t["ai_level2"])
        if base == "human_only":
            return (ann["level1"], ann["level2"]) if ann else None
        if base == "human_first":
            return (ann["level1"], ann["level2"]) if ann else (t["ai_level1"], t["ai_level2"])
        raise ValueError(f"unknown base mode: {base}")

    def _hit_info(self, cid: str, base: str) -> dict | None:
        pred = self._predictions.get(cid)
        target = self._target(cid, base)
        if not pred or pred["status"] != "ok" or target is None:
            return None
        ranked = pred["ranked"] or ([pred["choice_level2"]] if pred["choice_level2"] else [])
        l1, l2 = target
        return {
            "top1": pred["choice_level2"] == l2,
            "top5": l2 in ranked[:5],
            "top10": l2 in ranked[:10],
            "level1_top1": pred["choice_level1"] == l1,
        }

    def _match(
        self, cid: str, filter_name: str, level1: str, level2: str, q: str, base: str
    ) -> bool:
        t = self.tickets[cid]
        pred = self._predictions.get(cid)
        ann = self._annotations.get(cid)
        ok = bool(pred and pred["status"] == "ok")
        ranked = (pred["ranked"] if pred else []) if ok else []
        target = self._target(cid, base)
        target_l2 = target[1] if target else None

        if filter_name == "top1_mismatch":
            if not ok or target_l2 is None or pred["choice_level2"] == target_l2:
                return False
        elif filter_name == "top5_mismatch":
            if not ok or target_l2 is None or target_l2 in ranked[:5]:
                return False
        elif filter_name == "top10_mismatch":
            if not ok or target_l2 is None or target_l2 in ranked[:10]:
                return False
        elif filter_name == "unpredicted":
            if pred is not None:
                return False
        elif filter_name == "failed":
            if not (pred and pred["status"] == "error"):
                return False
        elif filter_name == "human_labeled":
            if ann is None:
                return False
        elif filter_name == "human_changed":
            if not (ann and (ann["level1"] != t["ai_level1"] or ann["level2"] != t["ai_level2"])):
                return False

        if level1 and t["ai_level1"] != level1:
            return False
        if level2 and t["ai_level2"] != level2:
            return False
        if q:
            needle = q.lower()
            hay = f"{cid}\n{t['title']}\n{t['description']}".lower()
            if needle not in hay:
                return False
        return True

    def _summary_row(self, cid: str, base: str) -> dict:
        t = self.tickets[cid]
        ann = self._annotations.get(cid)
        pred = self._predictions.get(cid)
        human_changed = bool(
            ann and (ann["level1"] != t["ai_level1"] or ann["level2"] != t["ai_level2"])
        )
        return {
            "id": cid,
            "seq": self.seq_of[cid],
            "title": t["title"],
            "ai_level1": t["ai_level1"],
            "ai_level2": t["ai_level2"],
            "pred": pred,
            "human": ann,
            "human_changed": human_changed,
            "hit": self._hit_info(cid, base),
        }

    def _filtered_ids(
        self, base: str, filter_name: str, level1: str, level2: str, q: str
    ) -> list[str]:
        return [
            cid
            for cid in self.order
            if self._match(cid, filter_name, level1, level2, q, base)
        ]

    def list_tickets(
        self,
        *,
        base: str = "human_first",
        filter_name: str = "all",
        level1: str = "",
        level2: str = "",
        q: str = "",
        page: int = 1,
        page_size: int = 50,
    ) -> dict:
        if base not in BASE_MODES:
            raise ValueError(f"invalid base: {base}")
        if filter_name not in FILTERS:
            raise ValueError(f"invalid filter: {filter_name}")
        page = max(1, page)
        page_size = min(max(1, page_size), 200)
        with self._lock:
            ids = self._filtered_ids(base, filter_name, level1, level2, q)
            total = len(ids)
            start = (page - 1) * page_size
            items = [self._summary_row(cid, base) for cid in ids[start : start + page_size]]
            return {"total": total, "page": page, "page_size": page_size, "items": items}

    def get_ticket(self, ticket_id: str, base: str = "human_first") -> dict:
        with self._lock:
            if ticket_id not in self.tickets:
                raise KeyError(ticket_id)
            row = self._summary_row(ticket_id, base)
            t = self.tickets[ticket_id]
            row.update(
                {
                    "description": t["description"],
                    "fields": t["fields"],
                    "target": self._target(ticket_id, base),
                }
            )
            return row

    def neighbor_ids(
        self,
        ticket_id: str,
        *,
        base: str = "human_first",
        filter_name: str = "all",
        level1: str = "",
        level2: str = "",
        q: str = "",
    ) -> dict:
        with self._lock:
            ids = self._filtered_ids(base, filter_name, level1, level2, q)
            if ticket_id not in ids:
                return {"prev_id": None, "next_id": None, "index": None, "total": len(ids)}
            idx = ids.index(ticket_id)
            prev_id = ids[idx - 1] if idx > 0 else None
            next_id = ids[idx + 1] if idx + 1 < len(ids) else None
            return {"prev_id": prev_id, "next_id": next_id, "index": idx + 1, "total": len(ids)}

    def metrics(
        self,
        *,
        base: str = "human_first",
        filter_name: str = "all",
        level1: str = "",
        level2: str = "",
        q: str = "",
    ) -> dict:
        with self._lock:
            ids = self._filtered_ids(base, filter_name, level1, level2, q)
            c = {
                "total": len(ids),
                "predicted_ok": 0,
                "predicted_failed": 0,
                "unpredicted": 0,
                "human_labeled": 0,
                "human_changed": 0,
                "scored": 0,
            }
            hits = {"top1": 0, "top5": 0, "top10": 0, "level1_top1": 0}
            for cid in ids:
                pred = self._predictions.get(cid)
                ann = self._annotations.get(cid)
                t = self.tickets[cid]
                if ann:
                    c["human_labeled"] += 1
                    if ann["level1"] != t["ai_level1"] or ann["level2"] != t["ai_level2"]:
                        c["human_changed"] += 1
                if pred is None:
                    c["unpredicted"] += 1
                elif pred["status"] == "ok":
                    c["predicted_ok"] += 1
                else:
                    c["predicted_failed"] += 1
                h = self._hit_info(cid, base)
                if h is not None:
                    c["scored"] += 1
                    for k in hits:
                        if h[k]:
                            hits[k] += 1
            rates = {
                k: (round(hits[k] / c["scored"] * 100, 2) if c["scored"] else None)
                for k in hits
            }
            filter_counts = self._filter_counts(base, level1, level2, q)
            return {
                "counts": c,
                "hits": hits,
                "rates": rates,
                "base": base,
                "filter_counts": filter_counts,
            }

    def _filter_counts(self, base: str, level1: str, level2: str, q: str) -> dict:
        out = dict.fromkeys(FILTERS, 0)
        for cid in self.order:
            if level1 and self.tickets[cid]["ai_level1"] != level1:
                continue
            if level2 and self.tickets[cid]["ai_level2"] != level2:
                continue
            if q and q.lower() not in f"{cid}\n{self.tickets[cid]['title']}\n{self.tickets[cid]['description']}".lower():
                continue
            out["all"] += 1
            pred = self._predictions.get(cid)
            ann = self._annotations.get(cid)
            t = self.tickets[cid]
            if pred is None:
                out["unpredicted"] += 1
            elif pred["status"] == "error":
                out["failed"] += 1
            elif pred["status"] == "ok":
                h = self._hit_info(cid, base)
                if h is not None:
                    if not h["top1"]:
                        out["top1_mismatch"] += 1
                    if not h["top5"]:
                        out["top5_mismatch"] += 1
                    if not h["top10"]:
                        out["top10_mismatch"] += 1
            if ann:
                out["human_labeled"] += 1
                if ann["level1"] != t["ai_level1"] or ann["level2"] != t["ai_level2"]:
                    out["human_changed"] += 1
        return out

    def annotate(
        self, ticket_id: str, level2: str | None, clear: bool = False, base: str = "human_first"
    ) -> dict:
        with self._lock:
            if ticket_id not in self.tickets:
                raise KeyError(ticket_id)
            if clear:
                self._annotations.pop(ticket_id, None)
                with self._connect() as conn:
                    conn.execute("DELETE FROM annotations WHERE ticket_id = ?", (ticket_id,))
                return self.get_ticket(ticket_id, base)
            if not level2 or level2 not in self.known_labels:
                raise ValueError(f"无效的二级分类: {level2!r}")
            level1 = self.level_map[level2]
            updated = _now()
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO annotations (ticket_id, level1, level2, updated_at) "
                    "VALUES (?, ?, ?, ?) ON CONFLICT(ticket_id) DO UPDATE SET "
                    "level1=excluded.level1, level2=excluded.level2, "
                    "updated_at=excluded.updated_at",
                    (ticket_id, level1, level2, updated),
                )
            self._annotations[ticket_id] = {
                "level1": level1,
                "level2": level2,
                "updated_at": updated,
            }
            return self.get_ticket(ticket_id, base)

    def save_prediction_ok(self, ticket_id: str, result: dict) -> None:
        ranked = [x for x in result.get("ranked_labels", []) if isinstance(x, str)]
        choice_l2 = result.get("choice_level2") or (ranked[0] if ranked else "")
        if choice_l2 and choice_l2 not in ranked:
            ranked = [choice_l2, *ranked]
        choice_l1 = result.get("choice_level1") or self.level_map.get(choice_l2, "")
        rec = {
            "status": "ok",
            "choice_level2": choice_l2,
            "choice_level1": choice_l1,
            "ranked": ranked[:10],
            "model": result.get("model"),
            "model_call_ms": result.get("model_call_ms"),
            "attempts": result.get("attempts"),
            "error": None,
            "predicted_at": _now(),
        }
        self._store_prediction(ticket_id, rec)

    def save_prediction_error(self, ticket_id: str, message: str) -> None:
        rec = {
            "status": "error",
            "choice_level2": None,
            "choice_level1": None,
            "ranked": [],
            "model": None,
            "model_call_ms": None,
            "attempts": None,
            "error": str(message)[:2000],
            "predicted_at": _now(),
        }
        self._store_prediction(ticket_id, rec)

    def _store_prediction(self, ticket_id: str, rec: dict) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO predictions (ticket_id, status, choice_level2, choice_level1, "
                    "ranked_json, model, model_call_ms, attempts, error, predicted_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(ticket_id) DO UPDATE SET status=excluded.status, "
                    "choice_level2=excluded.choice_level2, choice_level1=excluded.choice_level1, "
                    "ranked_json=excluded.ranked_json, model=excluded.model, "
                    "model_call_ms=excluded.model_call_ms, attempts=excluded.attempts, "
                    "error=excluded.error, predicted_at=excluded.predicted_at",
                    (
                        ticket_id,
                        rec["status"],
                        rec["choice_level2"],
                        rec["choice_level1"],
                        json.dumps(rec["ranked"], ensure_ascii=False),
                        rec["model"],
                        rec["model_call_ms"],
                        rec["attempts"],
                        rec["error"],
                        rec["predicted_at"],
                    ),
                )
            self._predictions[ticket_id] = rec

    def import_jsonl(self, text: str) -> dict:
        imported = 0
        skipped = 0
        errors = 0
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                errors += 1
                continue
            cid = obj.get("id") if isinstance(obj, dict) else None
            if cid not in self.tickets:
                skipped += 1
                continue
            ranked = obj.get("ranked_labels")
            if not isinstance(ranked, list) or not ranked:
                ranked = [obj.get("choice_level2")] if obj.get("choice_level2") else []
            ranked = [x for x in ranked if isinstance(x, str) and x in self.known_labels][:10]
            if not ranked:
                self.save_prediction_error(cid, "导入记录缺少有效候选标签")
                imported += 1
                continue
            self.save_prediction_ok(
                cid,
                {
                    "choice_level2": obj.get("choice_level2") or ranked[0],
                    "choice_level1": obj.get("choice_level1"),
                    "ranked_labels": ranked,
                    "model": obj.get("model"),
                    "model_call_ms": obj.get("model_call_ms") or obj.get("sample_ms"),
                    "attempts": obj.get("attempts"),
                },
            )
            imported += 1
        return {"imported": imported, "skipped_unknown": skipped, "invalid_lines": errors}

    def export_xlsx(self, base: str = "human_first") -> bytes:
        with self._lock:
            wb = Workbook()
            ws = wb.active
            ws.title = "test标注对比"
            headers = [
                "序号",
                "工单号",
                "标题",
                "工单描述",
                "原AI一级",
                "原AI二级",
                "人工一级",
                "人工二级",
                "人工改标",
                "人工更新时间",
                "推理状态",
                "模型一级(Top1)",
                "模型二级(Top1)",
                "Top1命中",
                "Top5命中",
                "Top10命中",
                "Top10候选(按名次)",
                "模型耗时ms",
                "推理时间",
                "错误信息",
            ]
            ws.append(headers)
            for cid in self.order:
                t = self.tickets[cid]
                ann = self._annotations.get(cid)
                pred = self._predictions.get(cid) or {}
                hit = self._hit_info(cid, base)

                def yn(v):
                    return "" if v is None else ("是" if v else "否")

                ws.append(
                    [
                        self.seq_of[cid],
                        _clean_cell(cid),
                        _clean_cell(t["title"]),
                        _clean_cell(t["description"]),
                        _clean_cell(t["ai_level1"]),
                        _clean_cell(t["ai_level2"]),
                        _clean_cell(ann["level1"]) if ann else "",
                        _clean_cell(ann["level2"]) if ann else "",
                        ("是" if ann and (
                            ann["level1"] != t["ai_level1"] or ann["level2"] != t["ai_level2"]
                        ) else ("否" if ann else "")),
                        ann["updated_at"] if ann else "",
                        ("成功" if pred.get("status") == "ok" else ("失败" if pred else "未推理")),
                        _clean_cell(pred.get("choice_level1") or ""),
                        _clean_cell(pred.get("choice_level2") or ""),
                        yn(hit["top1"]) if hit else "",
                        yn(hit["top5"]) if hit else "",
                        yn(hit["top10"]) if hit else "",
                        _clean_cell("\n".join(
                            f"{i + 1}. {label}" for i, label in enumerate(pred.get("ranked", []))
                        )),
                        pred.get("model_call_ms") or "",
                        pred.get("predicted_at") or "",
                        _clean_cell(pred.get("error") or ""),
                    ]
                )
            ws.freeze_panes = "A2"
            widths = [8, 30, 40, 60, 16, 24, 16, 24, 10, 22, 10, 16, 24, 10, 10, 10, 45, 12, 22, 30]
            for i, width in enumerate(widths, 1):
                ws.column_dimensions[get_column_letter(i)].width = width
            buf = io.BytesIO()
            wb.save(buf)
            return buf.getvalue()
