# scripts/migrate_year_index.py
"""把不带年份后缀的索引文件改名成带年份后缀的分片。

背景
----
上游 SXM-png.py / SXM-csv.py 每次导出都是整表覆盖写。如果 2021 与
2022 的数据都写进同一个名字（scale_info.json），后一年会盖掉前一年。
因此索引文件改为按年份分片：

    data/scale_info.json          -> data/scale_info_2021.json
    data/csv/sxm_z_metadata.json  -> data/csv/sxm_z_metadata_2021.json

年份不写死：本脚本从文件内容的 `source_file` 前缀（如
`20210802-...` -> 2021）推断，取众数；推断不出来时才要求显式传
`--year`。

安全设计
--------
* 默认 **dry-run**，只打印计划，不动文件；加 `--apply` 才真正改名。
* 改名（os.rename）而不是复制，避免留下两份同名索引造成歧义。
* `--apply` 前先备份到 `data/_year_index_backup_<时间戳>/`，
  再用**独立校验**（重新读盘、比对键集合与条数）确认无误；
  校验不通过会立刻回滚。
* 目标文件已存在时默认拒绝覆盖（除非 `--force`），防止误伤新数据。

用法
----
    # 1) 先看计划（默认 dry-run）
    python scripts/migrate_year_index.py

    # 2) 确认无误后执行
    python scripts/migrate_year_index.py --apply

    # 3) 只想搬其中一个
    python scripts/migrate_year_index.py --only scale_info --apply
"""

import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from utils.year_index import detect_year_from_source_file


def infer_year(data: dict, fallback=None):
    """从索引内容的 source_file 推断年份（众数）。"""
    if not isinstance(data, dict) or not data:
        return fallback
    counts = Counter()
    for value in data.values():
        if not isinstance(value, dict):
            continue
        year = detect_year_from_source_file(value.get('source_file', ''))
        if year:
            counts[year] += 1
    if not counts:
        return fallback
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def load_json(path):
    with open(path, 'r', encoding='utf-8') as handle:
        return json.load(handle)


def plan_one(label, old_path, make_new_path, year_override=None, force=False):
    """为单个文件生成迁移计划，返回 dict 或 None（无需迁移）。"""
    if not os.path.isfile(old_path):
        print(f"   · {label}: 旧文件不存在，跳过 ({old_path})")
        return None

    data = load_json(old_path)
    year = year_override or infer_year(data)
    if not year:
        print(f"   ! {label}: 无法从内容推断年份，且未指定 --year，跳过")
        return None

    new_path = make_new_path(year)
    entry = {
        'label': label,
        'old': old_path,
        'new': new_path,
        'year': year,
        'count': len(data),
        'keys': set(data),
        'force': force,
    }
    if os.path.abspath(old_path) == os.path.abspath(new_path):
        print(f"   · {label}: 已是目标命名，跳过")
        return None
    if os.path.isfile(new_path) and not force:
        print(f"   ! {label}: 目标已存在，跳过（要覆盖请加 --force）: {new_path}")
        return None
    print(f"   → {label}: [{year}] {len(data)} 条")
    print(f"       {os.path.relpath(old_path, Config.BASE_DIR)}"
          f"  ->  {os.path.relpath(new_path, Config.BASE_DIR)}")
    return entry


def verify(entry):
    """独立校验：重新读盘，比对键集合与条数。"""
    if not os.path.isfile(entry['new']):
        return False, '目标文件不存在'
    try:
        with open(entry['new'], 'r', encoding='utf-8') as handle:
            reloaded = json.load(handle, object_pairs_hook=dict)
    except Exception as error:  # noqa: BLE001
        return False, f'目标文件无法解析: {error}'
    if len(reloaded) != entry['count']:
        return False, f"条数不符: {len(reloaded)} != {entry['count']}"
    if set(reloaded) != entry['keys']:
        missing = len(entry['keys'] - set(reloaded))
        extra = len(set(reloaded) - entry['keys'])
        return False, f'键集合不符 (缺 {missing} / 多 {extra})'
    return True, 'OK'


def main():
    parser = argparse.ArgumentParser(description='索引文件年份分片迁移')
    parser.add_argument('--apply', action='store_true',
                        help='真正执行改名（默认只做 dry-run）')
    parser.add_argument('--year', default=None,
                        help='强制指定年份（内容推断不出时用）')
    parser.add_argument('--only', choices=['scale_info', 'sxm_metadata'],
                        default=None, help='只处理其中一个')
    parser.add_argument('--force', action='store_true',
                        help='目标文件已存在时也覆盖')
    args = parser.parse_args()

    print('=' * 66)
    print('索引文件年份分片迁移' + ('' if args.apply else '  [DRY-RUN]'))
    print('=' * 66)

    plans = []
    if args.only in (None, 'scale_info'):
        print('\n[1] 比例尺索引')
        entry = plan_one(
            'scale_info', Config.scale_info_path(None),
            lambda y: Config.scale_info_path(y),
            year_override=args.year, force=args.force)
        if entry:
            plans.append(entry)

    if args.only in (None, 'sxm_metadata'):
        print('\n[2] SXM 元数据索引')
        entry = plan_one(
            'sxm_z_metadata', Config.sxm_metadata_path(None),
            lambda y: Config.sxm_metadata_path(y),
            year_override=args.year, force=args.force)
        if entry:
            plans.append(entry)

    if not plans:
        print('\n没有需要迁移的文件。')
        return 0

    print('\n' + '-' * 66)
    print(f'共 {len(plans)} 个文件待迁移。')
    if not args.apply:
        print('当前为 dry-run，未做任何改动。确认后加 --apply 执行。')
        return 0

    # ---------- 备份 ----------
    stamp = time.strftime('%Y%m%d_%H%M%S')
    backup_dir = os.path.join(Config.DATA_DIR, f'_year_index_backup_{stamp}')
    os.makedirs(backup_dir, exist_ok=True)
    backups = {}
    for entry in plans:
        dest = os.path.join(backup_dir, os.path.basename(entry['old']))
        shutil.copy2(entry['old'], dest)
        backups[entry['old']] = dest
    print(f'\n已备份 {len(backups)} 个文件 -> {backup_dir}')
    for old, dest in backups.items():
        print(f'   {os.path.basename(old)}  ({os.path.getsize(dest)} bytes)')

    # ---------- 执行 + 校验 ----------
    print('\n开始改名...')
    done = []
    failure = None
    for entry in plans:
        try:
            if os.path.isfile(entry['new']) and entry['force']:
                os.remove(entry['new'])
            os.rename(entry['old'], entry['new'])
        except Exception as error:  # noqa: BLE001
            failure = (entry, f'改名失败: {error}')
            break

        ok, detail = verify(entry)
        if not ok:
            failure = (entry, f'校验失败: {detail}')
            break
        done.append(entry)
        print(f"   ✅ {entry['label']}: {os.path.basename(entry['new'])}"
              f"  [{entry['year']}] {entry['count']} 条  校验通过")

    if failure:
        entry, reason = failure
        print(f'\n❌ {entry["label"]}: {reason}')
        print('开始回滚...')
        for done_entry in reversed(done):
            try:
                if os.path.isfile(done_entry['new']):
                    os.rename(done_entry['new'], done_entry['old'])
            except Exception as error:  # noqa: BLE001
                print(f'   回滚失败 {done_entry["label"]}: {error}')
        try:
            if os.path.isfile(entry['new']) and not os.path.isfile(entry['old']):
                os.rename(entry['new'], entry['old'])
        except Exception:  # noqa: BLE001
            pass
        print('已回滚，磁盘保持原状。备份仍在: ' + backup_dir)
        return 1

    # ---------- 汇总 ----------
    print('\n' + '=' * 66)
    print('MIGRATE_OK')
    for entry in plans:
        print(f"   [{entry['year']}] {os.path.relpath(entry['new'], Config.BASE_DIR)}"
              f"  {entry['count']} 条")
    print(f'\n备份目录（确认无误后可删）: {backup_dir}')

    # 迁移后的磁盘真实状态
    print('\n当前 data/ 下的分片:')
    for path in Config.iter_scale_info_files():
        print(f"   {os.path.relpath(path, Config.BASE_DIR)}")
    for path in Config.iter_sxm_metadata_files():
        print(f"   {os.path.relpath(path, Config.BASE_DIR)}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
