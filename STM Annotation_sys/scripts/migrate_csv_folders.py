# -*- coding: utf-8 -*-
"""把 data/csv 里的 csv 按图片归档结构同步分类（一次性迁移脚本）。

与 migrate_json_folders.py 同一套口径，差别只在对应关系：

- 对应关系：图片 <stem>.png ↔ csv <stem>.csv
  （**stem 完全相同**，含结尾的 _Z；只是扩展名不同。
   注意这与 json 不同：json 是 <stem>.json，图片要去掉 _Z 才等于 json 的 stem。）
- 镜像 data/images/ 的结构：csv/good/、csv/bad/<类别>/、组合目录同名；
- 只搬"已归档图片"对应的 csv；未归档图片（顶层）的 csv 留在顶层；
- **非 .csv 文件一律不碰**（如 csv/sxm_z_metadata.json 是全局元数据索引，
  以 csv 文件名为键，属于整目录共用的配置，必须留在顶层）；
- shutil.move 幂等：目标已存在同名 csv 视为"已在位"跳过；
- data/annotations/（标注结果）完全不碰。

⚠️ 移动与校验/报告解耦：先完成移动并落盘，再单独做校验和报告，
   校验段出错也不会让"报告丢失 / 状态不明"。

用法：
  python scripts/migrate_csv_folders.py            # dry-run，只打印计划
  python scripts/migrate_csv_folders.py --apply    # 真正移动
"""
import argparse
import os
import shutil
import sys
import time

sys.stdout.reconfigure(encoding='utf-8')

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from config import Config

IMAGE_DIR = Config.IMAGE_DIR
CSV_DIR = Config.CSV_DIR
REPORT_PATH = os.path.join(Config.REPORT_DIR, 'csv_migration_20260930.txt')

#: 归档子目录（与 DataLoader.ARCHIVE_SUBDIRS 一致）
ARCHIVE_SUBDIRS = ('good', 'bad')


def image_stem_to_csv_stem(image_name: str) -> str:
    """图片文件名 -> 对应 csv 的 stem。

    20210817-...-005_Z.png -> 20210817-...-005_Z   （原样保留 _Z）
    """
    return os.path.splitext(image_name)[0]


def scan_image_layout() -> dict:
    """扫描 images 树，返回 {图片文件名: 相对目录}。

    相对目录：'' 顶层（未归档）、'good'、'bad/<组合>'。
    """
    layout = {}
    if not os.path.isdir(IMAGE_DIR):
        return layout
    for entry in sorted(os.listdir(IMAGE_DIR)):
        full = os.path.join(IMAGE_DIR, entry)
        if os.path.isfile(full) and entry.lower().endswith(
                tuple(Config.IMAGE_EXTENSIONS)):
            layout[entry] = ''
    for sub in ARCHIVE_SUBDIRS:
        root = os.path.join(IMAGE_DIR, sub)
        if not os.path.isdir(root):
            continue
        for current, _dirs, files in os.walk(root):
            for entry in sorted(files):
                if not entry.lower().endswith(tuple(Config.IMAGE_EXTENSIONS)):
                    continue
                if entry in layout:
                    continue
                rel = os.path.relpath(current, IMAGE_DIR)
                layout[entry] = rel.replace(os.sep, '/')
    return layout


def csv_files_flat() -> dict:
    """顶层 csv 文件：{stem: 文件名}（只认 .csv，非 csv 文件不参与）。"""
    out = {}
    if not os.path.isdir(CSV_DIR):
        return out
    for entry in sorted(os.listdir(CSV_DIR)):
        full = os.path.join(CSV_DIR, entry)
        if os.path.isfile(full) and entry.lower().endswith('.csv'):
            out[os.path.splitext(entry)[0]] = entry
    return out


def count_csv_tree(root: str) -> dict:
    """递归统计 csv 树每个目录里的 csv 数量：{相对目录: 数量}。"""
    counts = {}
    if not os.path.isdir(root):
        return counts
    for current, _dirs, files in os.walk(root):
        n = sum(1 for f in files if f.lower().endswith('.csv'))
        if n:
            rel = os.path.relpath(current, root).replace(os.sep, '/')
            counts[rel] = counts.get(rel, 0) + n
    return counts


def count_image_tree(root: str) -> dict:
    """递归统计 images 树每个目录里的图片数量：{相对目录: 数量}。"""
    counts = {}
    if not os.path.isdir(root):
        return counts
    for current, _dirs, files in os.walk(root):
        n = sum(1 for f in files
                if f.lower().endswith(tuple(Config.IMAGE_EXTENSIONS)))
        if n:
            rel = os.path.relpath(current, root).replace(os.sep, '/')
            counts[rel] = counts.get(rel, 0) + n
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true',
                        help='真正移动文件（默认 dry-run）')
    args = parser.parse_args()

    t0 = time.time()
    layout = scan_image_layout()
    archived = {name: rel for name, rel in layout.items() if rel}
    print(f'图片总数: {len(layout)}'
          f'（已归档 {len(archived)}，顶层未归档 {len(layout) - len(archived)}）')

    top_csv = csv_files_flat()
    print(f'csv 顶层文件: {len(top_csv)}')

    moved, in_place, missing_csv = [], [], []
    plan: dict = {}
    used_stems = set()

    for image_name, rel_dir in sorted(archived.items()):
        stem = image_stem_to_csv_stem(image_name)
        csv_name = top_csv.get(stem)
        if csv_name is None:
            missing_csv.append((image_name, rel_dir))
            continue
        if stem in used_stems:
            missing_csv.append((image_name, rel_dir + ' [csv被占用]'))
            continue
        used_stems.add(stem)

        target_dir = os.path.join(CSV_DIR, rel_dir)
        target = os.path.join(target_dir, csv_name)
        if os.path.isfile(target):
            in_place.append((csv_name, rel_dir))
            continue
        moved.append((csv_name, rel_dir))
        plan.setdefault(rel_dir, []).append(csv_name)

    # ---------------- 执行移动（与校验/报告解耦） ----------------
    move_errors = []
    if args.apply:
        for rel_dir, names in plan.items():
            target_dir = os.path.join(CSV_DIR, rel_dir)
            os.makedirs(target_dir, exist_ok=True)
            for csv_name in names:
                source = os.path.join(CSV_DIR, csv_name)
                target = os.path.join(target_dir, csv_name)
                try:
                    shutil.move(source, target)
                except Exception as error:  # noqa: BLE001
                    move_errors.append((csv_name, f'{rel_dir}: {error}'))
        # 移动完成后重算：把失败的从计划里剔除
        failed_names = {name for name, _ in move_errors}
        for rel_dir in list(plan):
            plan[rel_dir] = [n for n in plan[rel_dir] if n not in failed_names]
            if not plan[rel_dir]:
                del plan[rel_dir]
        moved = [(n, r) for (n, r) in moved if n not in failed_names]

    # ---------------- 计划输出 ----------------
    mode = 'APPLY（已实际移动）' if args.apply else 'DRY-RUN（未移动任何文件）'
    print()
    print(f'=== 迁移计划 [{mode}] ===')
    print(f'将移动 csv: {len(moved)}')
    for rel_dir, names in sorted(plan.items(), key=lambda kv: -len(kv[1])):
        print(f'   csv/{rel_dir}/  ←  {len(names)} 个')
    print(f'已在目标位置（跳过）: {len(in_place)}')
    print(f'已归档图片找不到 csv: {len(missing_csv)}')
    for name, rel in missing_csv[:10]:
        print(f'   {name}  (images/{rel})')
    if len(missing_csv) > 10:
        print(f'   ... 其余 {len(missing_csv) - 10} 条省略')

    remaining_top = sorted(
        n for s, n in top_csv.items() if s not in used_stems)
    print(f'留在顶层: {len(remaining_top)}'
          f'（未归档图片对应 + 无主 csv）')

    # ---------------- 校验 + 报告（独立段落，出错不影响"移动已完成"这一事实） ----------------
    if args.apply:
        print()
        try:
            print('=== 数量校验（目录级一一对应）===')
            img_counts = count_image_tree(IMAGE_DIR)
            csv_counts = count_csv_tree(CSV_DIR)
            all_ok = True
            for rel in sorted(set(img_counts) | set(csv_counts)):
                ni, nc = img_counts.get(rel, 0), csv_counts.get(rel, 0)
                ok = ni == nc
                if not ok:
                    all_ok = False
                print(f'   {"✅" if ok else "❌"} {rel}: 图片 {ni} / csv {nc}')
            n_top_img = img_counts.get('.', 0) or sum(
                1 for rel in layout.values() if not rel)
            n_top_csv = csv_counts.get('.', 0)
            print(f'   顶层: 图片 {n_top_img} / csv {n_top_csv}')
        except Exception as error:  # noqa: BLE001
            print(f'⚠️ 数量校验段异常（移动已完成，仅校验未完成）: {error}')
            all_ok = False

        # 文件名级交叉校验
        try:
            print()
            print('=== 文件名级交叉校验 ===')
            csv_now = {}   # stem -> 相对目录
            for current, _d, files in os.walk(CSV_DIR):
                for f in files:
                    if f.lower().endswith('.csv'):
                        rel = os.path.relpath(current, CSV_DIR)
                        rel = '' if rel == '.' else rel.replace(os.sep, '/')
                        csv_now.setdefault(os.path.splitext(f)[0], []).append(rel)
            bad = []
            for image_name, rel_dir in layout.items():
                stem = image_stem_to_csv_stem(image_name)
                got = csv_now.get(stem)
                if got is None:
                    bad.append((image_name, rel_dir, '缺失'))
                elif len(got) > 1:
                    bad.append((image_name, rel_dir, f'重复 {got}'))
                elif got[0] != rel_dir:
                    bad.append((image_name, rel_dir, f'错位 -> {got[0]}'))
            print(f'   图片 {len(layout)} 张，'
                  f'{"全部同目录一一对应 ✅" if not bad else f"异常 {len(bad)} 处 ❌"}')
            for name, want, why in bad[:10]:
                print(f'   ❌ {name}: 应在 {want or "(顶层)"}，{why}')
        except Exception as error:  # noqa: BLE001
            print(f'⚠️ 交叉校验段异常: {error}')
            bad = [('_', '_', str(error))]

        # 写报告（永远写，不因校验失败而丢失）
        try:
            os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
            with open(REPORT_PATH, 'w', encoding='utf-8') as handle:
                handle.write(f'csv 归档迁移报告 {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
                handle.write(f'模式: {mode}\n')
                handle.write(f'图片总数: {len(layout)}'
                             f'（已归档 {len(archived)}，顶层 {len(layout) - len(archived)}）\n')
                handle.write(f'移动 csv: {len(moved)}\n')
                for rel_dir, names in sorted(plan.items()):
                    handle.write(f'  csv/{rel_dir}/: {len(names)} 个\n')
                handle.write(f'已在目标位置: {len(in_place)}\n')
                handle.write(f'已归档图片找不到 csv: {len(missing_csv)}\n')
                for name, rel in missing_csv:
                    handle.write(f'  {name}  (images/{rel})\n')
                if move_errors:
                    handle.write(f'移动失败: {len(move_errors)}\n')
                    for name, why in move_errors:
                        handle.write(f'  {name}: {why}\n')
                handle.write(f'留在顶层: {len(remaining_top)}\n')
                for name in remaining_top:
                    handle.write(f'  {name}\n')
            print(f'\n报告: {REPORT_PATH}')
        except Exception as error:  # noqa: BLE001
            print(f'⚠️ 报告写入失败: {error}')

        print(f'耗时 {time.time() - t0:.1f}s')
        if not all_ok or move_errors:
            print('MIGRATE_VERIFY_FAIL')
        elif missing_csv or bad:
            print('MIGRATE_DONE_WITH_EXCEPTIONS')
        else:
            print('MIGRATE_OK')
    else:
        print('\n（dry-run 结束；确认计划无误后加 --apply 执行）')
        print('DRYRUN_OK')


if __name__ == '__main__':
    main()
