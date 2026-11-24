# -*- coding: utf-8 -*-
"""csv 与图片同构归档 —— 离屏回归测试（不依赖 Qt）。

用法:
  "python" scripts/test_csv_archive.py

覆盖:
  C1  图片名 -> csv 名映射（stem 完全相同，_Z 保留）
  C2  归档时 csv 同步搬到同构目录（good / bad 单类别 / 组合目录）
  C3  csv 缺失时图片照常归档，记入 csv_failed 不中断
  C4  归档幂等：重复 organize 不重复搬 csv
  C5  还原时 csv 同步搬回顶层
  C6  csv 目录不存在时整块静默跳过（不影响图片归档，不产生失败记录）
  C7  csv 目录里的非 .csv 文件（sxm_z_metadata.json 全局索引）一律不碰
  C8  目录级一一对应：images 子目录数量 == csv 子目录数量
  C9  build_plan_text 含 csv 行且不崩（csv_moved 是 int，不能 len()）
  C10 csv_dir 默认推导 = images 的同级 csv/
  C11 显式传入 csv_dir 时以传入为准
  C12 已在归档目录的图片（幂等分支）也会补搬 csv
  C13 csv 还原后仍能重新归档（往返一致）
  C14 无 _Z 后缀的图片名同样支持
"""
import json
import os
import shutil
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from config import Config

SBX = os.path.join(Config.BASE_DIR, '_sbx_%s' % time.strftime('%H%M%S'))
IMG = os.path.join(SBX, 'images')
JSN = os.path.join(SBX, 'json')
CSV = os.path.join(SBX, 'csv')
os.makedirs(IMG, exist_ok=True)
os.makedirs(JSN, exist_ok=True)
os.makedirs(CSV, exist_ok=True)
Config.IMAGE_DIR = IMG
Config.JSON_DIR = JSN
Config.CSV_DIR = CSV
Config.ANNOTATION_DIR = os.path.join(SBX, 'annotations')
os.makedirs(Config.ANNOTATION_DIR, exist_ok=True)
Config.MODEL_DIR = SBX
Config.MODEL_PATH = os.path.join(SBX, 'model.pth')

from core.image_organizer import ImageOrganizer

PASS_COUNT = [0]
FAIL_COUNT = [0]


def check(name, cond, detail=''):
    if cond:
        PASS_COUNT[0] += 1
        print('[PASS] %s' % name)
    else:
        FAIL_COUNT[0] += 1
        print('[FAIL] %s  %s' % (name, detail))


def make_triple(stem, label='好图片', suffix='_Z'):
    """在图片/json/csv 三个顶层各造一个配套文件，返回三个文件名。"""
    img_name = '%s%s.png' % (stem, suffix)
    json_name = '%s.json' % stem
    csv_name = '%s%s.csv' % (stem, suffix)
    with open(os.path.join(IMG, img_name), 'wb') as handle:
        handle.write(b'\x89PNG\r\n\x1a\n' + stem.encode('utf-8'))
    with open(os.path.join(JSN, json_name), 'w', encoding='utf-8') as handle:
        json.dump({'stem': stem, 'label': label}, handle, ensure_ascii=False)
    with open(os.path.join(CSV, csv_name), 'w', encoding='utf-8') as handle:
        handle.write('x,y\n0,0\n')
    return img_name, json_name, csv_name


# ---------- C1: 命名映射 ----------
check('C1a _Z 后缀保留',
      ImageOrganizer.image_to_csv_name('a-005_Z.png') == 'a-005_Z.csv',
      ImageOrganizer.image_to_csv_name('a-005_Z.png'))
check('C1b 无后缀原样',
      ImageOrganizer.image_to_csv_name('a-005.png') == 'a-005.csv',
      ImageOrganizer.image_to_csv_name('a-005.png'))
check('C1c jpg 扩展名',
      ImageOrganizer.image_to_csv_name('x_Y.jpg') == 'x_Y.csv',
      ImageOrganizer.image_to_csv_name('x_Y.jpg'))
check('C1d 与 json 映射规则确实不同（json 剥 _Z，csv 不剥）',
      ImageOrganizer.image_to_json_name('a_Z.png') == 'a.json'
      and ImageOrganizer.image_to_csv_name('a_Z.png') == 'a_Z.csv')
check('C1e 仅结尾 _Z 不相干（a_ZZ 保留）',
      ImageOrganizer.image_to_csv_name('a_ZZ.png') == 'a_ZZ.csv',
      ImageOrganizer.image_to_csv_name('a_ZZ.png'))

# ---------- C10/C11: csv_dir 推导 ----------
derived = ImageOrganizer(IMG, JSN)
check('C10 csv_dir 默认 = images 同级 csv/',
      os.path.abspath(derived.csv_dir)
      == os.path.abspath(os.path.join(os.path.dirname(IMG), 'csv')),
      derived.csv_dir)
other_csv = os.path.join(SBX, 'other_csv')
os.makedirs(other_csv, exist_ok=True)
explicit = ImageOrganizer(IMG, JSN, csv_dir=other_csv)
check('C11 显式 csv_dir 生效',
      os.path.abspath(explicit.csv_dir) == os.path.abspath(other_csv),
      explicit.csv_dir)

# ---------- C2: 归档同步搬 csv ----------
good_img, good_json, good_csv = make_triple('s_good_001')
bad_img, bad_json, bad_csv = make_triple('s_bad_001')
combo_img, combo_json, combo_csv = make_triple('s_combo_001')

org = ImageOrganizer(IMG, JSN)
result = org.organize({
    good_img: {'label': '好图片', 'bad_categories': []},
    bad_img: {'label': '图像模糊', 'bad_categories': ['图像模糊']},
    combo_img: {'label': '图像模糊', 'bad_categories': ['图像模糊', '不稳定']},
}, dry_run=False)

check('C2a 3 张图片归档完成', result['moved'] == 3, str(result['moved']))
check('C2b csv 同步 3 个', result['csv_moved'] == 3, str(result['csv_moved']))
check('C2c csv 无失败', result['csv_failed'] == 0, str(result['csv_failed_list']))
check('C2d good csv 就位',
      os.path.isfile(os.path.join(CSV, 'good', good_csv)),
      os.path.join(CSV, 'good', good_csv))
check('C2e bad 单类别 csv 就位',
      os.path.isfile(os.path.join(CSV, 'bad', 'blurry_image', bad_csv)))
check('C2f bad 组合目录 csv 就位',
      os.path.isfile(os.path.join(CSV, 'bad', 'blurry_image+unstable', combo_csv)))
check('C2g 图片侧与 csv 侧目录名一致',
      os.path.isdir(os.path.join(IMG, 'bad', 'blurry_image+unstable'))
      and os.path.isdir(os.path.join(CSV, 'bad', 'blurry_image+unstable')))
check('C2h csv 已从顶层搬走',
      not os.path.isfile(os.path.join(CSV, good_csv))
      and not os.path.isfile(os.path.join(CSV, bad_csv))
      and not os.path.isfile(os.path.join(CSV, combo_csv)))
check('C2i json 也照常同步（两套 sidecar 并存）',
      os.path.isfile(os.path.join(JSN, 'good', good_json))
      and result['json_moved'] == 3, str(result['json_moved']))

# ---------- C4: 幂等 ----------
result2 = org.organize({
    good_img: {'label': '好图片', 'bad_categories': []},
    bad_img: {'label': '图像模糊', 'bad_categories': ['图像模糊']},
    combo_img: {'label': '图像模糊', 'bad_categories': ['图像模糊', '不稳定']},
}, dry_run=False)
check('C4a 重复归档 0 移动', result2['moved'] == 0, str(result2['moved']))
check('C4b 计入 already', result2['already'] == 3, str(result2['already']))
check('C4c 重复归档 csv 不重复搬', result2['csv_moved'] == 0,
      str(result2['csv_moved']))
check('C4d csv 仍在位', os.path.isfile(os.path.join(CSV, 'good', good_csv)))
check('C4e 重复归档 csv 无失败记录', result2['csv_failed'] == 0,
      str(result2['csv_failed_list']))

# ---------- C3: csv 缺失不影响图片归档 ----------
orphan_img, orphan_json, _ = make_triple('s_orphan_001')
# 故意让 csv"缺失"：用**重命名进回收夹**代替 os.remove。
# 原因：宿主的 safe-delete 钩子会拦截 os.remove，同一 shell 会话里累计删除
# 超过阈值就会拒绝后续删除、把测试进程打死。改名同样达到"顶层没有这个 csv"
# 的效果，且完全不触发删除钩子。
TRASH = os.path.join(SBX, '_trash')
os.makedirs(TRASH, exist_ok=True)
os.rename(os.path.join(CSV, 's_orphan_001_Z.csv'),
          os.path.join(TRASH, 's_orphan_001_Z.csv'))
res3 = org.organize({orphan_img: {'label': '好图片', 'bad_categories': []}},
                    dry_run=False)
check('C3a 图片照常归档', res3['moved'] == 1, str(res3['moved']))
check('C3b 图片确实到 good/', os.path.isfile(os.path.join(IMG, 'good', orphan_img)))
check('C3c json 照常搬', res3['json_moved'] == 1, str(res3['json_moved']))
check('C3d 记入 csv_failed', res3['csv_failed'] == 1, str(res3['csv_failed_list']))
check('C3e 失败原因可读', '未找到' in res3['csv_failed_list'][0][1],
      str(res3['csv_failed_list']))

# ---------- C7: 非 csv 文件不碰 ----------
META = os.path.join(CSV, 'sxm_z_metadata.json')
with open(META, 'w', encoding='utf-8') as handle:
    json.dump({'a_Z.csv': {'unit': 'nm'}}, handle)
res_meta = org.organize({good_img: {'label': '好图片', 'bad_categories': []}},
                        dry_run=False)
check('C7a 全局索引仍在 csv 顶层', os.path.isfile(META))
check('C7b 索引内容未被改动',
      json.load(open(META, 'r', encoding='utf-8')) == {'a_Z.csv': {'unit': 'nm'}})
sub_non_csv = []
for cur, _d, files in os.walk(CSV):
    if os.path.abspath(cur) == os.path.abspath(CSV):
        continue
    sub_non_csv += [f for f in files if not f.lower().endswith('.csv')]
check('C7c 子目录里没有被搬进去的非 csv 文件', not sub_non_csv, str(sub_non_csv))

# ---------- C9: build_plan_text 不崩（csv_moved 是 int） ----------
check('C9a csv_moved 是整数计数',
      isinstance(result['csv_moved'], int), type(result['csv_moved']).__name__)
check('C9b csv_moved_list 是列表且长度一致',
      isinstance(result['csv_moved_list'], list)
      and len(result['csv_moved_list']) == result['csv_moved'],
      '%s / %s' % (type(result['csv_moved_list']).__name__,
                   len(result['csv_moved_list'])))
plan_text = None
try:
    plan_text = org.build_plan_text(result)
except Exception as error:  # noqa: BLE001
    plan_text = 'ERROR: %s' % error
check('C9c build_plan_text 正常返回（不抛 TypeError）',
      plan_text is not None and not plan_text.startswith('ERROR'),
      str(plan_text)[:120])
check('C9d 文本含 csv 同步行与实际数量',
      'csv' in plan_text and str(result['csv_moved']) in plan_text,
      str(plan_text)[:200])

empty_result = dict(result)
empty_result['csv_moved'] = 0
empty_result['csv_moved_list'] = []
try:
    txt_empty = org.build_plan_text(empty_result)
    empty_ok = 'csv' not in txt_empty
except Exception:  # noqa: BLE001
    empty_ok = False
check('C9e csv_moved=0 时不输出该行且不崩', empty_ok)

legacy = dict(result)
legacy.pop('csv_moved', None)
try:
    txt_legacy = org.build_plan_text(legacy)
    legacy_ok = 'csv' in txt_legacy
except Exception:  # noqa: BLE001
    legacy_ok = False
check('C9f 只有 csv_moved_list 时也能正常输出', legacy_ok)

# 带 csv 失败列表时也不崩
try:
    txt_fail = org.build_plan_text(res3)
    fail_ok = 'csv' in txt_fail
except Exception:  # noqa: BLE001
    fail_ok = False
check('C9g 有 csv 失败记录时输出正常', fail_ok)

# ---------- C8: 目录级一一对应 ----------
def count_in(root, exts):
    out = {}
    for cur, _d, files in os.walk(root):
        n = sum(1 for f in files if f.lower().endswith(exts))
        out[cur] = out.get(cur, 0) + n
    return out

img_counts = count_in(IMG, ('.png',))
csv_counts = count_in(CSV, ('.csv',))
rel_img = {os.path.relpath(k, IMG): v for k, v in img_counts.items()}
rel_csv = {os.path.relpath(k, CSV): v for k, v in csv_counts.items()}
diffs = [(k, rel_img.get(k, 0), rel_csv.get(k, 0))
         for k in sorted(set(rel_img) | set(rel_csv))
         if rel_img.get(k, 0) != rel_csv.get(k, 0)]
# s_orphan_001 是"故意删掉 csv"的样本：图片在 good/ 里但 csv 不存在，
# 因此 good/ 的差值恰好是 1，且这是**唯一**允许的差异。
check('C8a 除"无 csv 的样本"外每个目录图片数 == csv 数',
      diffs == [('good', 2, 1)], str(diffs))
check('C8b 顶层数量也一致',
      rel_img.get('.', 0) == rel_csv.get('.', 0),
      '图片 %s / csv %s' % (rel_img.get('.'), rel_csv.get('.')))
check('C8c 总数差值恰好等于"无 csv 的图片数"（1 张）',
      sum(rel_img.values()) == sum(rel_csv.values()) + 1,
      '图片 %s / csv %s' % (sum(rel_img.values()), sum(rel_csv.values())))

# ---------- C12: 已在归档目录的图片（幂等分支）也补搬 csv ----------
# 造一张图片：直接放在 images/good/ 里，csv 还在顶层
late_img = 's_late_001_Z.png'
late_csv = 's_late_001_Z.csv'
os.makedirs(os.path.join(IMG, 'good'), exist_ok=True)
with open(os.path.join(IMG, 'good', late_img), 'wb') as handle:
    handle.write(b'\x89PNG\r\n\x1a\n')
with open(os.path.join(CSV, late_csv), 'w', encoding='utf-8') as handle:
    handle.write('x,y\n1,1\n')
with open(os.path.join(JSN, 's_late_001.json'), 'w', encoding='utf-8') as handle:
    json.dump({'stem': 's_late_001'}, handle)

org_late = ImageOrganizer(IMG, JSN)
res_late = org_late.organize({late_img: {'label': '好图片', 'bad_categories': []}},
                             dry_run=False)
check('C12a 识别为 already', res_late['already'] == 1, str(res_late['already']))
check('C12b csv 被补搬到 good/',
      os.path.isfile(os.path.join(CSV, 'good', late_csv)),
      os.path.join(CSV, 'good', late_csv))
check('C12c csv 已不在顶层', not os.path.isfile(os.path.join(CSV, late_csv)))
check('C12d json 也被补搬到 good/',
      os.path.isfile(os.path.join(JSN, 'good', 's_late_001.json')))

# ---------- C14: 无 _Z 后缀 ----------
noz_img, noz_json, noz_csv = make_triple('s_noz_001', suffix='')
res_noz = org.organize({noz_img: {'label': '好图片', 'bad_categories': []}},
                       dry_run=False)
check('C14a 无 _Z 图片归档', res_noz['moved'] == 1, str(res_noz['moved']))
check('C14b 无 _Z csv 同步就位',
      os.path.isfile(os.path.join(CSV, 'good', noz_csv)),
      os.path.join(CSV, 'good', noz_csv))

# ---------- C5: 还原 ----------
restore_result = org.restore_from_folders()
check('C5a 图片还原', len(restore_result['restored']) >= 4,
      str(len(restore_result['restored'])))
check('C5b csv 同步还原（有 csv 的那些）',
      len(restore_result['csv_restored']) >= 3,
      str(restore_result['csv_restored']))
check('C5c good csv 回到顶层', os.path.isfile(os.path.join(CSV, good_csv)))
check('C5d bad csv 回到顶层', os.path.isfile(os.path.join(CSV, bad_csv)))
check('C5e 组合 csv 回到顶层', os.path.isfile(os.path.join(CSV, combo_csv)))
check('C5f json 也同步还原', os.path.isfile(os.path.join(JSN, good_json)))
csv_sub_left = []
for cur, _d, files in os.walk(CSV):
    if os.path.abspath(cur) == os.path.abspath(CSV):
        continue
    csv_sub_left += [os.path.join(cur, f) for f in files]
check('C5g csv 子目录已清空（不含全局索引）',
      not [p for p in csv_sub_left if p.lower().endswith('.csv')],
      str(csv_sub_left[:5]))

# ---------- C13: 还原后可重新归档（往返一致） ----------
org_rt = ImageOrganizer(IMG, JSN)
res_rt = org_rt.organize({
    good_img: {'label': '好图片', 'bad_categories': []},
    combo_img: {'label': '图像模糊', 'bad_categories': ['图像模糊', '不稳定']},
}, dry_run=False)
check('C13a 往返后图片重新归档', res_rt['moved'] == 2, str(res_rt['moved']))
check('C13b 往返后 csv 重新归档', res_rt['csv_moved'] == 2, str(res_rt['csv_moved']))
check('C13c 往返后 csv 落点正确',
      os.path.isfile(os.path.join(CSV, 'good', good_csv))
      and os.path.isfile(os.path.join(CSV, 'bad', 'blurry_image+unstable', combo_csv)))

# ---------- C6: csv 目录不存在时静默跳过 ----------
SBX2 = os.path.join(SBX, 'nosub')
IMG2 = os.path.join(SBX2, 'images')
JSN2 = os.path.join(SBX2, 'json')
os.makedirs(IMG2, exist_ok=True)
os.makedirs(JSN2, exist_ok=True)
img2, json2, _ = make_triple('s_nocsv_001')
# 把刚造的三件套挪到第二个沙盒（csv 不挪 → CSV 目录不存在）
shutil.move(os.path.join(IMG, img2), os.path.join(IMG2, img2))
shutil.move(os.path.join(JSN, json2), os.path.join(JSN2, json2))
org2 = ImageOrganizer(IMG2, JSN2)
check('C6a 推导出的 csv_dir 确实不存在',
      not os.path.isdir(org2.csv_dir), org2.csv_dir)
res6 = org2.organize({img2: {'label': '好图片', 'bad_categories': []}},
                     dry_run=False)
check('C6b 图片照常归档', res6['moved'] == 1, str(res6['moved']))
check('C6c json 照常归档', res6['json_moved'] == 1, str(res6['json_moved']))
check('C6d csv 无任何失败记录（静默跳过）', res6['csv_failed'] == 0,
      str(res6['csv_failed_list']))
check('C6e csv 字段仍在返回里', res6['csv_moved'] == 0 and res6['csv_moved_list'] == [])
try:
    txt6 = org2.build_plan_text(res6)
    ok6 = 'csv' not in txt6
except Exception:  # noqa: BLE001
    ok6 = False
check('C6f 无 csv 时报告不出现 csv 行', ok6)

print()
print('==== PASS %d / FAIL %d ====' % (PASS_COUNT[0], FAIL_COUNT[0]))
print('sandbox: %s' % SBX)
sys.exit(0 if FAIL_COUNT[0] == 0 else 1)
