"""Synchronize the classifier YAML with the two taxonomy sheets, without reading tickets."""

import argparse
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "taxonomy/工单分类说明.xlsx"
TARGET = ROOT / "taxonomy/spec.yaml"


def read_spec(source):
    book = load_workbook(source, read_only=True)
    try:
        header, *classes = book["分类说明"].values
        rule_header, *rules = book["全局规则"].values
    finally:
        book.close()
    if header != ("一级分类", "二级分类", "分类定义", "分类 include", "分类 exclude", "分类 samples"):
        raise ValueError("分类说明表头发生变化")
    if rule_header != ("规则编号", "规则名称", "规则定义", "示例"):
        raise ValueError("全局规则表头发生变化")
    if not classes or not rules or any(not isinstance(x, str) or not x.strip()
                                       for row in classes + rules for x in row):
        raise ValueError("分类或全局规则存在缺失字段")
    names = {row[1] for row in classes}
    if len(names) != len(classes) or "others" not in names or "redirect_to_human" in names:
        raise ValueError("二级分类重复、缺少 others 或占用保留的人工转交标识")
    if len({row[0] for row in rules}) != len(rules):
        raise ValueError("规则编号重复")
    labels = []
    for parent, name, definition, include, exclude, samples in classes:
        missing = set(re.findall("“([^”]+)”", exclude)) - names
        if missing:
            raise ValueError(f"{name} 引用了不存在的分类 {sorted(missing)}")
        labels.append(dict(name=name, level1=parent,
                           type="fallback" if name == "others" else "specific",
                           definition=definition, include=include, exclude=exclude,
                           examples=samples.splitlines()))
    return dict(global_rules=[dict(id=i, title=t, text=d, example=s) for i, t, d, s in rules],
                labels=labels, redirect_label="redirect_to_human")


def main():
    parser = argparse.ArgumentParser(description="从工单分类说明生成 taxonomy/spec.yaml")
    parser.add_argument("--check", action="store_true", help="只核对分类内容，不写入")
    args = parser.parse_args()
    spec = read_spec(SOURCE)
    if args.check:
        if yaml.safe_load(TARGET.read_text(encoding="utf-8")) != spec:
            parser.error("规范与分类说明不一致，请运行 scripts/sync_spec.py 更新")
    else:
        text = ("# 由 pre-processing/scripts/sync_spec.py 从 taxonomy/工单分类说明.xlsx 生成。\n"
                "# name 对应二级分类，level1 对应一级分类。others 仅用于信息不足。\n"
                "# redirect_label 是人工转交标识，不参与业务分类。\n\n")
        text += yaml.safe_dump(spec, allow_unicode=True, sort_keys=False, width=4096)
        if yaml.safe_load(text) != spec:
            raise ValueError("YAML 回读不一致")
        TARGET.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=TARGET.parent) as directory:
            temp = Path(directory) / TARGET.name
            temp.write_text(text, encoding="utf-8")
            temp.replace(TARGET)
    print(f"{len({x['level1'] for x in spec['labels']})} 个一级分类，"
          f"{len(spec['labels'])} 个二级分类，{len(spec['global_rules'])} 条全局规则")


if __name__ == "__main__":
    main()
