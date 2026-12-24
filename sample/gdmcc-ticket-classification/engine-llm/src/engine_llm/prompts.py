"""Prompt presets (full / compact), strict output contract and tolerant JSON extraction."""

import hashlib
import json
from typing import Protocol

from .errors import OutputParseError
from .rules import Rules

PROMPT_VERSION = "3"
MODES = ("full", "compact", "head1")
USER_TEMPLATE = "工单标题：{title}\n工单描述：{description}"
TOP_K = 10

RETRY_FEEDBACK = (
    "上一次回复不符合输出契约。请重新判断，并且只输出一个严格 JSON 对象："
    '{"labels": ["<首选二级分类名>", "<第二候选>", "……"]}。labels 必须是按可能性从高到低排列、'
    "互不相同的候选二级标签名（尽量给满 10 个，至少 1 个），第一个为 Top-1 首选。"
    "不要代码围栏或解释，每个名称都必须逐字来自给定候选列表。"
)


class TicketLike(Protocol):
    title: str
    description: str


def _render_global_rules(rules: Rules) -> str:
    lines = []
    for item in rules.global_rules:
        prefix = " ".join(p for p in (item.get("id"), item.get("title")) if p)
        line = f"- {prefix + '：' if prefix else ''}{item['text']}"
        examples = item.get("examples") or []
        if examples:
            line += " 例：" + "；".join(examples)
        lines.append(line)
    return "\n".join(lines)


def _output_contract(rules: Rules) -> str:
    return (
        "## 输出契约与首选裁决规则\n"
        "只输出一个严格 JSON 对象，不要输出 markdown 代码围栏、分析过程或任何解释：\n"
        '{"labels": ["<首选二级分类名>", "<第二候选>", "……"]}\n'
        "首选（labels[0]）裁决纪律（最重要）：\n"
        "1. labels[0] 必须是你若只被允许输出一个标签时会独立选出的唯一最准确二级标签："
        "先按“只选一个”的标准定死首选，再列其余候选。\n"
        "2. 定首选前核对首选与次候选的纳入和排除条件；若次候选能被排除条件排除则排除它，"
        "并按业务规则优先具体业务对象/动作专类，不用宽泛标签替代已明确的专类。\n"
        "3. 第 2～10 项只是按可能性递减排列的备查候选，不得为了凑列表、保守对冲或偏选宽泛词而改变 labels[0]。\n"
        "格式要求：\n"
        f"- labels 为 1～{TOP_K} 个互不相同的字符串，按可能性从高到低排列，第一个即 Top-1 最终结果；"
        "尽量给满 10 个，至少 1 个。\n"
        f"- 每个名称都必须逐字等于上方候选二级分类列表中的名称之一（共 {len(rules.labels)} 个）；"
        "不要输出一级分类名。\n"
        f"- 不要输出保留码 {rules.redirect_label}，也不要自造候选列表之外的名称。"
    )


def _head_boundary_prompt() -> str:
    return (
        "## 头部高频易混场景边界复核（辅助首选，不替代上方纳入/排除条款）\n"
        "定 labels[0] 前，针对下方高频争抢首选的易混关系，按 G07/G12/G16/G17/G23 与各类排除条款逐项自检：\n"
        "1. 套餐升降档方向（G07）：“主套餐降档”仅限明确表达降档/降低档次，或同口径新旧基础月租明确更低；"
        "只给目标月租价、同价换方案或仅写优惠后实付金额时不得推断降档，按“主套餐办理/变更”等对应条款判定。\n"
        "2. 退费诉求与资费单价争议（G12）：用户直接要求退费/赔偿且未指明计费差错、未在争议每GB或每分钟单价时，"
        "优先核对“要求退费/赔偿”条款；不要把一般扣费不满都归到仅针对单价/超套餐收费标准的"
        "“套外单价/适用资费争议”。“多项移动资费争议”须符合同时质疑多项收费且共同原因不清楚的纳入与排除条件。\n"
        "3. 排除条件回查：选定候选后必须再读它的 exclude 条款；若 exclude 指向另一具体类且工单符合该类定义，"
        "按 G17 改归排除指向类。通用/宽泛标签不得替代已明确业务对象的专类（G23）。\n"
        "4. 兜底边界（G16）：“描述无实质内容”仅限空白、孤立数字、纯模板占位等无业务事实的情况；"
        "能识别业务对象但缺关键事实才考虑 others，两者都不得抢占已有明确事实支撑的业务专类。"
    )


def build_system_prompt(rules: Rules, mode: str = "full") -> str:
    if mode not in MODES:
        raise ValueError(f"Unknown prompt mode {mode!r}; expected one of {MODES}")

    if mode in ("full", "head1"):
        parts = [
            "## 任务说明",
            rules.instructions,
            "## 全局分类规则",
            _render_global_rules(rules),
            f"## 候选二级分类（共 {len(rules.labels)} 个）",
        ]
        blocks = []
        for idx, opt in enumerate(rules.options, 1):
            lines = [f"### {idx}. {opt['name']}", f"定义：{opt['definition']}"]
            if opt["include"]:
                lines.append("纳入：" + "；".join(opt["include"]))
            if opt["exclude"]:
                lines.append("排除：" + "；".join(opt["exclude"]))
            if opt["samples"]:
                lines.append("示例：" + "；".join(opt["samples"]))
            blocks.append("\n".join(lines))
        parts.append("\n\n".join(blocks))
        if mode == "head1":
            parts.append(_head_boundary_prompt())
        parts.append(_output_contract(rules))
        return "\n\n".join(parts)

    parts = [
        "## 任务说明",
        "你是中国移动工单分类器。以工单描述里的事实和本次诉求为主，工单标题仅作对象、故障或上下文补充，"
        "从下方候选二级分类中选出最有可能的二级分类并按可能性排序（第一个为最准确的首选；"
        "确实缺少关键事实时把兜底类放在首位）。",
        f"## 候选二级分类（共 {len(rules.labels)} 个，名称：定义）",
        "\n".join(f"{idx}. {opt['name']}：{opt['definition']}" for idx, opt in enumerate(rules.options, 1)),
        _output_contract(rules),
    ]
    return "\n\n".join(parts)


def build_user_prompt(ticket: TicketLike) -> str:
    return USER_TEMPLATE.format(title=ticket.title, description=ticket.description)


def prompt_fingerprint(rules: Rules, mode: str) -> dict:
    system = build_system_prompt(rules, mode)
    payload = {
        "version": PROMPT_VERSION,
        "mode": mode,
        "system": system,
        "user_template": USER_TEMPLATE,
        "retry_feedback": RETRY_FEEDBACK,
    }
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {
        "prompt_version": PROMPT_VERSION,
        "prompt_mode": mode,
        "prompt_sha256": digest,
        "system_prompt_chars": len(system),
        "system_prompt_utf8_bytes": len(system.encode("utf-8")),
    }


def extract_first_json_object(text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        raise OutputParseError("Model response is empty")
    stripped = text.strip()
    try:
        whole = json.loads(stripped)
    except json.JSONDecodeError:
        whole = None
    if isinstance(whole, dict):
        return whole

    decoder = json.JSONDecoder()
    for index, char in enumerate(stripped):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(stripped, index)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise OutputParseError("No JSON object found in model response")


def parse_ranked_labels(text: str, valid_labels, max_items: int = TOP_K) -> list[str]:
    if type(max_items) is not int or max_items < 1:
        raise ValueError("max_items must be a positive integer")
    valid = valid_labels if isinstance(valid_labels, (set, frozenset)) else set(valid_labels)
    obj = extract_first_json_object(text)
    raw = obj.get("labels")
    if not isinstance(raw, list) or not raw:
        raise OutputParseError("JSON object must contain a nonempty array field 'labels'")
    for item in raw:
        if not isinstance(item, str) or item not in valid:
            raise OutputParseError(f"Invalid or disallowed label in 'labels': {str(item)[:80]!r}")

    seen: set[str] = set()
    ordered: list[str] = []
    for item in raw:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
            if len(ordered) >= max_items:
                break
    return ordered


def parse_label(text: str, valid_labels) -> str:
    valid = valid_labels if isinstance(valid_labels, (set, frozenset)) else set(valid_labels)
    obj = extract_first_json_object(text)
    label = obj.get("label")
    if not isinstance(label, str) or not label:
        raise OutputParseError("JSON object must contain a nonempty string field 'label'")
    if label not in valid:
        raise OutputParseError(f"Label {label[:80]!r} is not in the allowed label set")
    return label
