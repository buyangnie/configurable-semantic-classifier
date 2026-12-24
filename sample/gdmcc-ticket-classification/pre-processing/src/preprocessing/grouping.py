"""Group repeated cases without consulting labels. Only matching views are normalized."""

import re
import unicodedata
from collections import Counter, defaultdict

# Export IDs and service serials are much stronger evidence than a shared phone number.
REFERENCE = re.compile(r"EVENT_[A-Z_]+_\d{9}_\d{10}(?!\d)|(?<!\d)\d{14}X\d{9}(?!\d)", re.I)
TRAILER = re.compile(r"【工单号[：:][^【】]*?建单人联系电话[^【】]*】")
TEMPLATE = re.compile(
    r"#同步要素#是否119\+融宽客户:[是否]#同步要素#|"
    r"【(?:热线|在线)客服受理-智能】|"
    r"客户来电反映xx月份,xx\(业务名称\).*?客户要求xxx,请协助处理,谢谢。|"
    r"【涉及业务】.*?(?=【办理部门】).*?【到期时间】[\d:\s/-]*|"
    r"【(?:办理部门|办理工号|办理渠道|接入渠道|业务流水|本省渠道名称|本省渠道编码)】[^【\n]*"
)
VARIABLE = re.compile(
    r"\d{4}[-/年.]\d{1,2}[-/月.]\d{1,2}日?|\d{1,2}月\d{1,2}日|"
    r"\d{1,2}:\d{2}(?::\d{2})?|1\d{2}\*{4}\d{4}|"
    r"[a-z0-9]{12,}|\d{7,}"
)
# Keep amounts, allowances and destination numbers such as 10086 meaningful.
PUNCT = re.compile(r"[^a-z0-9\u3400-\u9fff]+")
PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")


def core(desc):
    text = unicodedata.normalize('NFKC', desc).lower()
    text = re.sub(r"专区表单填写情况:.*?【客户套餐类型】:[^\n*]*", "", text, flags=re.S)
    text = re.sub(r"工单来源:广东手机网络投诉预处理专区|【受理号码】:?", "", text)
    if "工单来源:上网定界预处理" in text:
        # Automatic diagnostic logs are template output, not a customer narrative.
        text = re.sub(r"工单来源:上网定界预处理|【(?:定界类型|手机号码|对端号码|流水号|最近15天[^】]*|"
                      r"定界结果|定界结论|根因维护方|处理建议)】:[^\n]*", "", text)
    text = TEMPLATE.sub('', TRAILER.sub('', text))
    text = VARIABLE.sub('', REFERENCE.sub('', text))
    return PUNCT.sub('', text)


def groups(rows):
    parent = list(range(len(rows)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    evidence = Counter()

    def join(i, j, reason):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)
            evidence[reason] += 1

    seen = {}
    texts, phones = [], []
    for i, r in enumerate(rows):
        title, desc = r['input']['title'], r['input']['description']
        keys = [('exact', (title, desc))]
        refs = REFERENCE.findall(' '.join([r['id'], title, desc]))
        keys.extend(('reference', ref.upper()) for ref in sorted(set(refs)))
        text = core(desc)
        # Short template fragments and bare IDs are not evidence of a shared event.
        if len(text) >= 12 and len(set(text)) >= 7:
            keys.append(('normalized', text))
        for key in keys:
            join(i, seen.setdefault(key, i), key[0])
        texts.append(text)
        phones.append(set(PHONE.findall(TRAILER.sub('', desc))))

    # Prefix filtering: a Jaccard match >= 0.80 must share at least one
    # of the rarest floor(0.2 * n) + 1 trigrams in the query.
    grams = [set(t[j:j+3] for j in range(len(t)-2)) if len(t) >= 24 else set()
             for t in texts]
    freq = Counter(g for gs in grams for g in gs)
    index = defaultdict(list)
    by_phone = defaultdict(list)
    for i, gs in enumerate(grams):
        if not gs:
            continue
        n = len(gs)
        candidates = set()
        for g in sorted(gs, key=lambda x: (freq[x], x))[:n//5+1]:
            candidates.update(index[g])
        for p in phones[i]:
            candidates.update(by_phone[p])
            by_phone[p].append(i)
        for j in sorted(candidates):
            other = grams[j]
            if find(i) == find(j):
                continue
            # With the same phone, permit more edits to a follow-up narrative.
            threshold = 65 if phones[i] & phones[j] else 80
            if 100 * min(n, len(other)) < threshold * max(n, len(other)):
                continue
            shared = len(gs & other)
            if 100 * shared >= threshold * (n + len(other) - shared):
                join(i, j, 'similar')
        for g in gs:
            index[g].append(i)
    result = defaultdict(list)
    for i in range(len(rows)):
        result[find(i)].append(i)
    return list(result.values()), dict(evidence)
