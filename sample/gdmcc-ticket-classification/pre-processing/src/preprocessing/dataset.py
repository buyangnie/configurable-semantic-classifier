"""Deterministic group-stratified JSONL export of the labeled ticket workbook."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from openpyxl import load_workbook

from .cli import DEFAULT_SOURCE
from .grouping import groups

PARTS = ('train', 'val', 'test')
RATIOS = (70, 15, 15)
COLUMNS = ('一级分类', '二级分类', '工单号', '标题', '工单类型', '提交人', '提交人所属组织',
           '当前处理人/组', '当前处理人所属组织', '当前流程任务', '到达时间', '系统类型', '工单描述', '建单时间')


def tickets(path):
    book = load_workbook(path, read_only=True)
    try:
        if len(book.sheetnames) != 1:
            raise ValueError("标注表应只有一张工作表")
        records = book.active.values
        if next(records, None) != COLUMNS:
            raise ValueError("标注表的字段或列顺序不符")
        ids, parents = set(), {}
        for pos, values in enumerate(records, 2):
            data = dict(zip(COLUMNS, ('' if x is None else x for x in values), strict=True))
            key = data.pop('工单号')
            a, b = data.pop('一级分类'), data.pop('二级分类')
            title, desc = data.pop('标题'), data.pop('工单描述')
            if not all(isinstance(x, str) and x.strip() for x in (key, a, b, title, desc)):
                raise ValueError(f"第 {pos} 行关键字段为空或格式错误")
            if key in ids or parents.setdefault(b, a) != a:
                raise ValueError(f"第 {pos} 行工单号重复或分类映射冲突")
            ids.add(key)
            yield dict(id=key, input=dict(title=title, description=desc),
                        label=dict(level1=a, level2=b), metadata=data)
    finally:
        book.close()


def required(n):
    if n == 1:
        return (0,)
    if n == 2:
        return (0, 2)
    return (0, 1, 2)


def partition(rows, blocks, seed):
    """Place mixed and large groups first. Repair total counts only with free singletons."""
    rng = random.Random(seed)
    labels = [r['label']['level2'] for r in rows]
    totals = Counter(labels)
    sizes = [Counter(labels[i] for i in block) for block in blocks]
    available = Counter(k for block in sizes for k in block)
    remaining = available.copy()
    seen = [Counter() for _ in PARTS]
    counts = [Counter() for _ in PARTS]
    target = [round(len(rows)*r/100) for r in RATIOS]
    target[0] += len(rows)-sum(target)
    capacity = target.copy()
    order = list(range(len(blocks)))
    rng.shuffle(order)
    order.sort(key=lambda g: (-len(sizes[g]), -len(blocks[g]), min(available[k] for k in sizes[g])))
    chosen = {}

    def cost(k, part, delta):
        # Incremental squared deviation, weighted so smaller classes retain influence.
        error = counts[part][k] - totals[k]*RATIOS[part]/100
        return (2*delta*error + delta*delta)/totals[k]

    for g in order:
        block = sizes[g]
        def score(part):
            train_loss = coverage_loss = 0
            for k in block:
                missing = [j for j in required(available[k]) if not seen[j][k] and j != part]
                train_loss += int(0 in missing and remaining[k] == 1)
                coverage_loss += max(0, len(missing) - remaining[k] + 1)
            loss = sum(cost(k, part, n) for k, n in block.items())
            return train_loss, coverage_loss, loss, -capacity[part], part

        part = min(range(3), key=score)
        chosen[g] = part
        capacity[part] -= len(blocks[g])
        counts[part].update(block)
        seen[part].update(block.keys())
        remaining.subtract(block.keys())

    # Each eligible move decreases the total absolute size error by two.
    while min(capacity) < 0:
        moves = []
        for g, src in chosen.items():
            if len(blocks[g]) != 1 or capacity[src] >= 0:
                continue
            k = labels[blocks[g][0]]
            if seen[src][k] <= 1 or available[k] < 7:
                continue
            for dst in range(3):
                if capacity[dst] > 0:
                    moves.append((cost(k, src, -1)+cost(k, dst, 1), g, src, dst, k))
        if not moves:
            break
        _, g, src, dst, k = min(moves)
        chosen[g] = dst
        for part, delta in ((src, -1), (dst, 1)):
            capacity[part] -= delta
            seen[part][k] += delta
            counts[part][k] += delta

    parts = [[] for _ in PARTS]
    for g, part in chosen.items():
        parts[part].extend(blocks[g])
    for indices in parts:
        rng.shuffle(indices)
    if sorted(i for indices in parts for i in indices) != list(range(len(rows))):
        raise ValueError("分组有重复或遗漏")
    for k, n in available.items():
        if any(not seen[j][k] for j in required(n)):
            raise ValueError(f"分组冲突，无法满足二级分类覆盖要求：{k}")
    return parts, available


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(source, output, seed=42, check=False):
    source, output = Path(source), Path(output)
    if not check and output.exists() and any(output.iterdir()):
        raise FileExistsError("输出目录非空，请用 --check 核验或另选 --output")
    fingerprint = digest(source)
    rows = list(tickets(source))
    if not rows or fingerprint != digest(source):
        raise ValueError("输入为空或读取期间发生变化")
    blocks, reasons = groups(rows)
    parts, available = partition(rows, blocks, seed)
    owners = {i: p for p, indices in enumerate(parts) for i in indices}
    if any(len({owners[i] for i in block}) != 1 for block in blocks):
        raise ValueError("一个关联组跨越多个数据集")
    stats = dict(version=1, seed=seed, ratios_percent=dict(zip(PARTS, RATIOS)),
                 source=dict(name=source.name, sha256=fingerprint, rows=len(rows)),
                 groups=len(blocks), grouped_links=reasons, largest_group=max(map(len, blocks)),
                 level2_classes=len(available), files={})
    if not check:
        output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=None if check else output.parent) as tmp:
        stage = Path(tmp)/'dataset'
        stage.mkdir()
        for name, indices in zip(PARTS, parts):
            path = stage/(name+'.jsonl')
            with path.open('w', encoding='utf-8', newline='\n') as file:
                for i in indices:
                    file.write(json.dumps(rows[i], ensure_ascii=False, separators=(',', ':'))+'\n')
            with path.open(encoding='utf-8') as file:
                for line, i in zip(file, indices, strict=True):
                    if json.loads(line) != rows[i]:
                        raise ValueError(f"{name} 回读核对失败")
            stats['files'][path.name] = dict(rows=len(indices), sha256=digest(path),
                level2_classes=len({rows[i]['label']['level2'] for i in indices}))
        (stage/'manifest.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2)+'\n',
                                           encoding='utf-8')
        if check:
            for file in stage.iterdir():
                if digest(output/file.name) != digest(file):
                    raise ValueError(f"复算不一致：{file.name}")
        else:
            stage.rename(output)
    return stats


def main():
    parser = argparse.ArgumentParser(description="按二级分类分层，关联工单整组划分")
    parser.add_argument('--input', type=Path,
                        default=DEFAULT_SOURCE.with_name('ticket-data-clean-labeled.xlsx'))
    parser.add_argument('--output', type=Path, help="默认在输入文件同级的 dataset 下生成文件")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--check', action='store_true', help="复算后核对已有文件，不覆盖")
    args = parser.parse_args()
    try:
        stats = export(args.input, args.output or args.input.parent/'dataset', args.seed, args.check)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"处理失败：{exc}\n")
    print("核验通过" if args.check else "生成完成", {k: v['rows'] for k,v in stats['files'].items()})


if __name__ == '__main__':
    main()
