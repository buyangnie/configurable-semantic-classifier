import hashlib
from importlib.resources import files

import pytest

from preprocessing import EXCLUDED_DOMAINS, resolve_domain


def test_original_taxonomy_snapshot():
    data = files("preprocessing").joinpath("taxonomy.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == (
        "db748a8a42103582c13c92324133d9e218ebf29a6fffe84144fc2c8e8789e371"
    )
    assert set(EXCLUDED_DOMAINS) == {"集团/政企", "家庭宽带/固网", "缴费/账务/发票"}


@pytest.mark.parametrize("number, title, description, expected", [
    # A forced number prefix beats both a body match and a scene override.
    ("EVENT_ESOP01", "", "手机号码办理宽带", "集团/政企"),
    ("EVENT_DICT01", "", "流量费用疑问", "集团/政企"),
    ("EVENT_1258301", "", "请核查政企项目收入计划", "家庭宽带/固网"),
    ("xEVENT_ESOP", "", "申请套餐变更", "套餐/资费"),
    # First matching rule in taxonomy order wins, irrespective of word position.
    ("A", "", "发票涉及流量包", "流量/上网"),
    ("A", "", "套餐附带宽带", "家庭宽带/固网"),
    ("A", "", "集团编号有误，请查流量", "集团/政企"),
    ("A", "", "请核实账单", "缴费/账务/发票"),
    # Metadata stripping and title fallback never alter the output cells.
    ("A", "客户名称:【电子发票】", "【工单号：宽带】请处理", "缴费/账务/发票"),
    ("A", "客户名称:【家庭宽带】", "申请补卡", "号码/账户/SIM"),
    ("A", "客户名称:【集团V网】", "请处理", "集团/政企"),
    ("A", "", "#同步要素#是否119+融宽客户:否 宽带#同步要素#想换套餐", "套餐/资费"),
    # Winning scene vs. mere mention, including the T3 quality gate.
    ("A", "", "套餐已办理，需核查收入计划。", "集团/政企"),
    ("A", "", "请确认专网的流量服务是否已经正常完成，麻烦尽快回复一下。", "集团/政企"),
    ("A", "", "请检查专网流量", "流量/上网"),
    ("A", "", "集团客户的流量费用非常高，用户投诉流量消耗太快，请核实用量并给出解释", "流量/上网"),
    ("A", "", "****", "未明确业务"),
    ("", "", "", "未明确业务"),
])
def test_final_domain(number, title, description, expected):
    assert resolve_domain(number, title, description) == expected
