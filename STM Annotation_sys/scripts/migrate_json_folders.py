# -*- coding: utf-8 -*-
"""把 data/json 里的 json 按图片归档结构同步分类（一次性迁移脚本）。

规则（2026-09-30 与用户确认）：
- 镜像 data/images/ 的结构：json/good/、json/bad/<类别>/、组合目录同名；
- 对应关系：图片 <stem>_Z.png ↔ json <stem>.json（图片 stem 去掉结尾 _Z，
  与 json stem 严格相等才匹配——不用宽松匹配，宁缺毋滥）；
- 只搬"已归档图片"对应的 json；未归档图片（顶层）的 json 留在顶层；
- 匹配不上的文件一律留在原地，最后出报告；
- shutil.move 幂等：目标已存在同名 json 视为"已在位"跳过；
- data/annotations/（标注结果）完全不碰。

用法：
  python scripts/migrate_json_folders.py            # dry-run，只打印计划
  python scripts/migrate_json_folders.py --apply    # 真正移动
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
JSON_DIR = Config.JSON_DIR
REPORT_PATH = os.path.join(Config.REPORT_DIR, 'json_migration_20260930.txt')

#: 归档子目录（与 DataLoader.ARCHIVE_SUBDIRS 一致）
ARCHIVE_SUBDIRS = ('good', 'bad')


def image_stem_to_json_stem(image_name: str) -> str:
    """图片文件名 -> 对应 json 的 stem。

    20210817-...-005_Z.png -> 20210817-...-005
    xxx.png（无 _Z 后缀）  -> xxx
    """
    stem = os.path.splitext(image_name)[0]
    if stem.endswith('_Z'):
        stem = stem[:-2]
    return stem


def scan_image_layout() -> dict:
    """扫描 images 树，返回 {图片文件名: 相对目录}。

    相对目录：'' 顶层（未归档）、'good'、'bad/<组合>'。
    图片名在项目内唯一（iter_image_files 同款口径）。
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true',
                        help='真正移动文件（默认 dry-run）')
    args = parser.parse_args()

    t0 = time.time()
    layout = scan_image_layout()
    archived = {name: rel for name, rel in layout.items() if rel}
    print(f'图片总数: {len(layout)}（已归档 {len(archived)}，顶层未归档 {len(layout) - len(archived)}）')

    # 顶层 json 索引（只扫顶层——迁移源就是顶层）
    top_jsons = {}
    for entry in sorted(os.listdir(JSON_DIR)):
        full = os.path.join(JSON_DIR, entry)
        if os.path.isfile(full) and entry.endswith('.json'):
            top_jsons[os.path.splitext(entry)[0]] = entry
    print(f'json 顶层文件: {len(top_jsons)}')

    moved, in_place, missing_json = [], [], []
    plan: dict = {}
    used_json_stems = set()

    for image_name, rel_dir in sorted(archived.items()):
        json_stem = image_stem_to_json_stem(image_name)
        json_name = top_jsons.get(json_stem)
        if json_name is None:
            missing_json.append((image_name, rel_dir))
            continue
        if json_stem in used_json_stems:
            missing_json.append((image_name, rel_dir + ' [json被占用]'))
            continue
        used_json_stems.add(json_stem)

        source = os.path.join(JSON_DIR, json_name)
        target_dir = os.path.join(JSON_DIR, rel_dir)
        target = os.path.join(target_dir, json_name)
        if os.path.isfile(target):
            in_place.append((json_name, rel_dir))
            continue
        moved.append((json_name, rel_dir))
        plan.setdefault(rel_dir, []).append(json_name)
        if args.apply:
            os.makedirs(target_dir, exist_ok=True)
            try:
                shutil.move(source, target)
            except Exception as error:  # noqa: BLE001
                moved.pop()  # 回退计划计数
                plan[rel_dir].remove(json_name)
                missing_json.append((image_name, f'{rel_dir} [移动失败: {error}]'))

    # 匹配不上任何已归档图片的顶层 json（含未归档图片对应的——本来就留顶层）
    leftover = [name for stem, name in top_jsons.items()
                if stem not in used_json_stems]

    print()
    mode = 'APPLY（已实际移动）' if args.apply else 'DRY-RUN（未移动任何文件）'
    print(f'=== 迁移计划 [{mode}] ===')
    print(f'将移动 json: {len(moved)}')
    for rel_dir, names in sorted(plan.items()):
        print(f'   json/{rel_dir}/  ←  {len(names)} 个')
    print(f'已在目标位置（跳过）: {len(in_place)}')
    print(f'已归档图片找不到 json: {len(missing_json)}')
    for name, rel in missing_json[:10]:
        print(f'   {name}  (images/{rel})')
    if len(missing_json) > 10:
        print(f'   ... 其余 {len(missing_json) - 10} 条省略')
    print(f'留在顶层（未归档图片对应 + 无主）: {len(leftover)}')

    if args.apply:
        # 逐目录校验：json 子目录数量 == images 对应目录数量
        print()
        print('=== 数量校验 ===')
        all_ok = True
        img_dirs, json_dirs = {}, {}
        for sub in ARCHIVE_SUBDIRS:
            img_root = os.path.join(IMAGE_DIR, sub)
            json_root = os.path.join(JSON_DIR, sub)
            if os.path.isdir(img_root):
                for current, _d, files in os.walk(img_root):
                    rel = os.path.relpath(current, IMAGE_DIR).replace(os.sep, '/')
                    n = sum(1 for f in files
                            if f.lower().endswith(tuple(Config.IMAGE_EXTENSIONS)))
                    if n:
                        img_dirs[rel] = img_dirs.get(rel, 0) + n
            if os.path.isdir(json_root):
                for current, _d, files in os.walk(json_root):
                    rel = os.path.relpath(current, JSON_DIR).replace(os.sep, '/')
                    n = sum(1 for f in files if f.endswith('.json'))
                    if n:
                        json_dirs[rel] = json_dirs.get(rel, 0) + n
            for rel in sorted(set(img_dirs) | set(json_dirs)):
                ni, nj = img_dirs.get(rel, 0), json_dirs.get(rel, 0)
                ok = ni == nj
                all_ok = all_ok and ok
                print(f'   {"✅" if ok else "❌"} {rel}: 图片 {ni} / json {nj}')
        n_left_img = sum(1 for rel in layout.values() if not rel)
        print(f'   顶层: 图片 {n_left_img} / json 剩余 {len(leftover)}'
              f'（应相等或差值为无主 json）')

        # 写报告
        os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
        with open(REPORT_PATH, 'w', encoding='utf-8') as handle:
            handle.write(f'json 归档迁移报告 {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
            handle.write(f'模式: {mode}\n')
            handle.write(f'移动 json: {len(moved)}\n')
            for rel_dir, names in sorted(plan.items()):
                handle.write(f'  json/{rel_dir}/: {len(names)} 个\n')
            handle.write(f'已在目标位置: {len(in_place)}\n')
            handle.write(f'已归档图片找不到 json: {len(missing_json)}\n')
            for name, rel in missing_json:
                handle.write(f'  {name}  (images/{rel})\n')
            handle.write(f'留在顶层: {len(leftover)}\n')
            for name in sorted(leftover):
                handle.write(f'  {name}\n')
        print(f'\n报告: {REPORT_PATH}')
        print(f'耗时 {time.time() - t0:.1f}s')
        print('MIGRATE_OK' if all_ok and not missing_json else
              'MIGRATE_DONE_WITH_EXCEPTIONS' if all_ok else 'MIGRATE_VERIFY_FAIL')
    else:
        print('\n（dry-run 结束；确认计划无误后加 --apply 执行）')
        print('DRYRUN_OK')


if __name__ == '__main__':
    main()
