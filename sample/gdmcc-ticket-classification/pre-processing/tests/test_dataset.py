from collections import Counter

import pytest

from preprocessing.dataset import partition
from preprocessing.grouping import core, groups


def sample(key, text, label='A'):
    return dict(id=key, input=dict(title='示例', description=text), label=dict(level2=label))


def test_event_and_service_links_are_transitive_across_labels():
    event = 'EVENT_TS_GZ_123456789_1234567890'
    serial = '20260101123456X123456789'
    rows = [sample(event, '改套餐'), sample('b', f'跟进 {event} 原单{serial}', 'B'),
            sample('c', '再次联系'+serial), sample('d', '改套餐'), sample('e', '改套餐价格')]
    assert groups(rows)[0] == [[0, 1, 2, 3], [4]]


def test_normalization_does_not_change_input_or_remove_plan_price():
    s = '2026年1月9日客户要求将号码13900000001的主套餐改为39元方案'
    t = '2026年2月3日客户要求将号码13900000002的主套餐改为39元方案'
    assert core(s) == core(t)
    assert core(s) != core(s.replace('39元', '49元'))
    rows = [sample('a', s), sample('b', t)]
    assert groups(rows)[0] == [[0, 1]]
    assert rows[0]['input']['description'] == s


def test_template_is_not_the_event():
    template = ('工单来源：广东手机网络投诉预处理专区\n专区表单填写情况：'
                '【影响范围】：周围客户都出现\n【是否ABC类客户】：否\n【客户套餐类型】：4G套餐\n')
    assert groups([sample('a', template+'上不了网'), sample('b', template+'打不出电话')])[0] == [[0], [1]]


def test_near_duplicate_with_small_edit():
    text = '客户明确表示本人之前并没有办理这项业务请提供原始订购记录及相关受理凭证核实该问题'
    assert groups([sample('a', text), sample('b', text+'谢谢')])[1] == {'similar': 1}


def test_rare_labels_and_atomic_groups():
    labels = 'A'+'BB'+'CCC'+'D'*6+'E'*40
    rows = [sample(str(i), '', x) for i, x in enumerate(labels)]
    blocks = [[0, 1]] + [[i] for i in range(2, len(labels))]
    parts, _ = partition(rows, blocks, 42)
    assert parts == partition(rows, blocks, 42)[0]
    assert sorted(i for p in parts for i in p) == list(range(len(labels)))
    assert {0, 1} <= set(parts[0])
    stats = [Counter(labels[i] for i in p) for p in parts]
    assert [p['B'] for p in stats] == [1, 0, 1]
    assert [p['C'] for p in stats] == [1, 1, 1]
    assert [p['D'] for p in stats] == [4, 1, 1]
    with pytest.raises(ValueError, match='重复或遗漏'):
        partition(rows, blocks[:-1], 42)
