# scripts/import_annotations.py
"""平移/导入别人电脑上完成的标注结果。

程序识别一张图片的评判结果，靠的是**文件名**：

    标注文件  data/annotations/<图片全名>.json
    字典键    <图片全名>            （文件名去掉 .json，扩展名保留）

所以只要对方电脑上的图片文件名与本机完全一致，把他的
``data/annotations/*.json`` 复制到本机的 ``data/annotations/`` 即可直接生效，
不需要做任何转换。

本脚本就是为这件事服务的：先把对方给的标注与你本机的图片做一次
**文件名级交叉校验**，报告哪些能对上、哪些对不上、哪些解析不了，
确认无误后再落盘。默认只做体检（dry-run），加 ``--apply`` 才真正复制。

用法
----
    # 1) 体检：只看报告，不动任何文件
    python scripts/import_annotations.py --src "D:/别人的电脑/annotations"

    # 2) 确认后落盘（不覆盖本机已有标注）
    python scripts/import_annotations.py --src "D:/别人的电脑/annotations" --apply

    # 3) 对方改过某几张、要覆盖本机旧结果
    python scripts/import_annotations.py --src "..." --apply --overwrite

退出码：0 = 体检通过（或落盘成功）；1 = 存在需要人工处理的失配。
"""

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from utils.data_loader import DataLoader

#: 读取标注时的编码尝试顺序。utf-8-sig 必须排在前面——别的电脑上
#: 用记事本/部分编辑器存 JSON 会带 UTF-8 BOM，普通 utf-8 会直接解析失败。
ENCODINGS = ['utf-8-sig', 'utf-8', 'gbk', 'gb2312', 'latin-1', 'cp1252']

#: 合法的主标签。出现列表外的取值时报告里会提示（不阻断导入）。
KNOWN_LABELS = {
    '好图片', '不确定', '未分类', '无用图像',
    '图像模糊', '噪音过大', '针尖问题', '仪器故障', '不稳定', '漂移',
    # 自动标注早期版本可能写入的笼统标签
    '坏图片',
}


def read_annotation(path):
    """读取一份标注 json，返回 (数据, 错误信息)。

    数据为 None 表示彻底读不出来。
    """
    for encoding in ENCODINGS:
        try:
            with open(path, 'r', encoding=encoding) as handle:
                data = json.load(handle)
            if not isinstance(data, dict):
                return None, 'JSON 顶层不是对象'
            return data, None
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        except OSError as error:
            return None, f'读取失败: {error}'
    try:
        with open(path, 'r', encoding='utf-8-sig', errors='ignore') as handle:
            data = json.load(handle)
        return (data, None) if isinstance(data, dict) else (None, 'JSON 顶层不是对象')
    except Exception as error:  # noqa: BLE001
        return None, f'编码均无法解析: {error}'


def collect_local_images():
    """本机全部图片文件名（含归档子目录）→ 绝对路径。"""
    loader = DataLoader()
    return {name: path for name, path in loader.iter_image_files()}


def scan_source(src_dir):
    """扫描来源目录，返回 (entries, unreadable)。

    entries: [{'key','file','ann','image'}]，key 即图片全名。
    unreadable: [(文件名, 原因)]。
    """
    entries = []
    unreadable = []
    for entry in sorted(os.listdir(src_dir)):
        full = os.path.join(src_dir, entry)
        if os.path.isdir(full):
            continue
        if not entry.lower().endswith('.json'):
            continue
        ann, error = read_annotation(full)
        if ann is None:
            unreadable.append((entry, error))
            continue
        # 键 = 文件名去掉 .json。图片全名带扩展名（..._Z.png），
        # 所以键不带 .json 但保留 .png。
        key = entry[:-len('.json')]
        entries.append({
            'key': key,
            'file': entry,
            'ann': ann,
            'image': ann.get('image') or key,
        })
    return entries, unreadable


def build_plan(entries, local_images, existing):
    """把来源条目分成可导入 / 已存在 / 失配三类。"""
    matched, already, missing = [], [], []
    for item in entries:
        key = item['key']
        # 优先按文件名匹配；不行再退回 image 字段（个别导出工具只写字段）
        target_key = key if key in local_images else None
        if target_key is None and item['image'] in local_images:
            target_key = item['image']
        if target_key is None:
            missing.append(item)
            continue
        item = dict(item, target_key=target_key)
        if target_key in existing:
            already.append(item)
        else:
            matched.append(item)
    return matched, already, missing


def render(entries, matched, already, missing, unreadable, local_images,
           dest_dir, apply_mode, overwrite):
    """生成体检报告文本。"""
    lines = []
    lines.append('=' * 72)
    lines.append('标注导入体检报告')
    lines.append('=' * 72)
    lines.append(f'来源文件数      : {len(entries) + len(unreadable)}')
    lines.append(f'本机图片总数    : {len(local_images)}')
    lines.append(f'目标目录        : {dest_dir}')
    lines.append(f'本机已有标注数  : {len(os.listdir(dest_dir)) if os.path.isdir(dest_dir) else 0}')
    lines.append('')
    lines.append(f'✅ 可导入（新标注）        : {len(matched)}')
    lines.append(f'⚠️  已存在（本机已有同图标注）: {len(already)}')
    lines.append(f'❌ 失配（本机没有这张图）  : {len(missing)}')
    lines.append(f'💥 无法解析（编码/格式问题）: {len(unreadable)}')
    lines.append('')

    if matched:
        lines.append('-' * 72)
        lines.append(f'可导入明细（最多展示 30 条，共 {len(matched)} 条）')
        lines.append('-' * 72)
        for item in matched[:30]:
            label = item['ann'].get('label', '')
            cats = item['ann'].get('bad_categories') or []
            extra = f'  [{", ".join(cats)}]' if cats else ''
            lines.append(f'  {item["target_key"]}  ->  {label}{extra}')
        if len(matched) > 30:
            lines.append(f'  ... 其余 {len(matched) - 30} 条略')

    if already:
        lines.append('')
        lines.append('-' * 72)
        lines.append(f'已存在明细（{"将覆盖" if overwrite else "默认跳过，本机结果优先"}）')
        lines.append('-' * 72)
        for item in already[:30]:
            local_label = (item.get('local') or {}).get('label', '?')
            src_label = item['ann'].get('label', '')
            flag = '  (内容相同)' if local_label == src_label else '  (内容不同)'
            lines.append(f'  {item["target_key"]}  本机={local_label}  来源={src_label}{flag}')
        if len(already) > 30:
            lines.append(f'  ... 其余 {len(already) - 30} 条略')

    if missing:
        lines.append('')
        lines.append('-' * 72)
        lines.append(f'失配明细（最多展示 30 条，共 {len(missing)} 条）')
        lines.append('-' * 72)
        lines.append('  说明：这些标注对应的图片在本机找不到。多半是两边图片文件名')
        lines.append('        不一致（多了/少了 _Z、大小写不同、批量重命名过）。')
        for item in missing[:30]:
            lines.append(f'  {item["key"]}')
        if len(missing) > 30:
            lines.append(f'  ... 其余 {len(missing) - 30} 条略')
        lines.append('')
        lines.append('  提示：可用 --rename-map 传一份「来源名=本机名」的对照表来建立映射，')
        lines.append('        或直接在两边把图片名统一后再导入。')

    if unreadable:
        lines.append('')
        lines.append('-' * 72)
        lines.append(f'无法解析明细（共 {len(unreadable)} 条）')
        lines.append('-' * 72)
        for name, reason in unreadable[:30]:
            lines.append(f'  {name}  ->  {reason}')

    lines.append('')
    lines.append('=' * 72)
    if not apply_mode:
        lines.append('当前是体检模式（dry-run），没有改动任何文件。')
        lines.append('确认无误后加 --apply 再跑一次即可落盘。')
    else:
        lines.append('落盘完成。')
    lines.append('=' * 72)
    return '\n'.join(lines)


def apply_import(matched, already, overwrite, src_dir, dest_dir):
    """把可导入条目复制到目标目录，返回 (复制数, 跳过数, 失败列表)。"""
    os.makedirs(dest_dir, exist_ok=True)
    copied = skipped = 0
    failed = []

    def _copy(item, key):
        nonlocal copied
        src = os.path.join(src_dir, item['file'])
        dst = os.path.join(dest_dir, f'{key}.json')
        try:
            shutil.copy2(src, dst)
            copied += 1
        except OSError as error:
            failed.append((item['file'], str(error)))

    for item in matched:
        _copy(item, item['target_key'])

    for item in already:
        if not overwrite:
            skipped += 1
            continue
        _copy(item, item['target_key'])

    return copied, skipped, failed


def main():
    parser = argparse.ArgumentParser(
        description='把别的电脑上完成的标注结果平移到本机 data/annotations/')
    parser.add_argument('--src', required=True,
                        help='来源目录（对方给的 annotations 目录）')
    parser.add_argument('--dest', default=None,
                        help='目标目录，默认 Config.ANNOTATION_DIR')
    parser.add_argument('--apply', action='store_true',
                        help='真正复制文件（不加则只体检）')
    parser.add_argument('--overwrite', action='store_true',
                        help='本机已有同图标注时用来源覆盖（默认保留本机）')
    parser.add_argument('--report', default=None,
                        help='把报告另存到指定文件')
    parser.add_argument('--allow-missing', action='store_true',
                        help='即使有失配也返回退出码 0')
    args = parser.parse_args()

    src_dir = os.path.abspath(args.src)
    dest_dir = os.path.abspath(args.dest or Config.ANNOTATION_DIR)

    if not os.path.isdir(src_dir):
        print(f'❌ 来源目录不存在: {src_dir}')
        return 1

    local_images = collect_local_images()
    entries, unreadable = scan_source(src_dir)
    existing_keys = set()
    if os.path.isdir(dest_dir):
        existing_keys = {f[:-len('.json')] for f in os.listdir(dest_dir)
                         if f.endswith('.json')}
    existing_map = {}
    for key in existing_keys:
        data, _err = read_annotation(os.path.join(dest_dir, f'{key}.json'))
        existing_map[key] = data or {}

    matched, already, missing = build_plan(entries, local_images, existing_keys)
    for item in already:
        item['local'] = existing_map.get(item['target_key'], {})

    # 标签取值体检（不阻断，只提示）
    odd_labels = {}
    for item in entries:
        label = item['ann'].get('label', '')
        if label and label not in KNOWN_LABELS:
            odd_labels[label] = odd_labels.get(label, 0) + 1

    copied = skipped = 0
    failed = []
    if args.apply:
        copied, skipped, failed = apply_import(
            matched, already, args.overwrite, src_dir, dest_dir)

    text = render(entries, matched, already, missing, unreadable,
                  local_images, dest_dir, args.apply, args.overwrite)

    if odd_labels:
        text += '\n\n⚠️ 标签取值提示（不在已知分类里，可能是对方自定义的标签）:\n'
        for label, count in sorted(odd_labels.items(), key=lambda kv: -kv[1]):
            text += f'   {label}  x{count}\n'

    if args.apply:
        text += (f'\n本次复制: {copied} 份    跳过(本机已有): {skipped} 份'
                 f'    失败: {len(failed)} 份\n')
        for name, reason in failed[:10]:
            text += f'   {name}: {reason}\n'

    print(text)
    if args.report:
        with open(args.report, 'w', encoding='utf-8') as handle:
            handle.write(text)
        print(f'\n报告已保存: {args.report}')

    if missing or unreadable or failed:
        return 0 if args.allow_missing else 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
