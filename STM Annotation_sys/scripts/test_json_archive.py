# -*- coding: utf-8 -*-
"""json 与图片同构归档 —— 离屏回归测试（不依赖 Qt）。

用法:
  "python" scripts/test_json_archive.py

覆盖:
  J1  图片名 -> json 名映射（_Z 后缀 / 无后缀 / 多位）
  J2  归档时 json 同步搬到同构目录（good / bad 单类别 / 组合目录）
  J3  json 缺失时图片照常归档，记入 json_failed 不中断
  J4  归档幂等：重复 organize 不产生重复、json 不重复搬
  J5  还原时 json 同步搬回顶层
  J6  DataLoader.load_json_file_list 递归含子目录
  J7  DataLoader.find_json_path 顶层/子目录/未找到
  J8  DataLoader.load_json_data 能从子目录读到内容
  J9  build_image_json_mapping 归档后仍 100% 匹配（含 _Z 图片名）
  J10 归档后 find_matching_json + load_json_data 全链路可用（模拟预测/训练读特征）
  J11 顶层未归档的图片 json 不受影响（留在顶层）
  J12 目录级一一对应：每个 images 子目录的图片数 == json 子目录的 json 数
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
os.makedirs(IMG, exist_ok=True)
os.makedirs(JSN, exist_ok=True)
Config.IMAGE_DIR = IMG
Config.JSON_DIR = JSN
Config.ANNOTATION_DIR = os.path.join(SBX, 'annotations')
os.makedirs(Config.ANNOTATION_DIR, exist_ok=True)
Config.MODEL_DIR = SBX
Config.MODEL_PATH = os.path.join(SBX, 'model.pth')

from core.image_organizer import ImageOrganizer
from utils.data_loader import DataLoader

PASS_COUNT = [0]
FAIL_COUNT = [0]


def check(name, cond, detail=''):
    if cond:
        PASS_COUNT[0] += 1
        print('[PASS] %s' % name)
    else:
        FAIL_COUNT[0] += 1
        print('[FAIL] %s  %s' % (name, detail))


def make_pair(stem, label='好图片', cats=None, ext='.png', suffix='_Z'):
    """在图片顶层 + json 顶层各造一对文件，返回图片名与 json 名。"""
    img_name = '%s%s%s' % (stem, suffix, ext)
    json_name = '%s.json' % stem
    with open(os.path.join(IMG, img_name), 'wb') as handle:
        handle.write(b'\x89PNG\r\n\x1a\n' + stem.encode('utf-8'))
    with open(os.path.join(JSN, json_name), 'w', encoding='utf-8') as handle:
        json.dump({'stem': stem, 'label': label}, handle, ensure_ascii=False)
    return img_name, json_name


# ---------- J1: 命名映射 ----------
check('J1a _Z 后缀', ImageOrganizer.image_to_json_name('a-005_Z.png') == 'a-005.json',
      ImageOrganizer.image_to_json_name('a-005_Z.png'))
check('J1b 无后缀', ImageOrganizer.image_to_json_name('a-005.png') == 'a-005.json',
      ImageOrganizer.image_to_json_name('a-005.png'))
check('J1c jpg 扩展名', ImageOrganizer.image_to_json_name('x_Y.jpg') == 'x_Y.json',
      ImageOrganizer.image_to_json_name('x_Y.jpg'))
check('J1d 仅 _Z 结尾才剥离', ImageOrganizer.image_to_json_name('a_ZZ.png') == 'a_ZZ.json',
      ImageOrganizer.image_to_json_name('a_ZZ.png'))

# ---------- J2: 归档同步搬 json ----------
good_img, good_json = make_pair('s_good_001')
bad_img, bad_json = make_pair('s_bad_001')
combo_img, combo_json = make_pair('s_combo_001')

org = ImageOrganizer(IMG, JSN)
result = org.organize({
    good_img: {'label': '好图片', 'bad_categories': []},
    bad_img: {'label': '图像模糊', 'bad_categories': ['图像模糊']},
    combo_img: {'label': '图像模糊', 'bad_categories': ['图像模糊', '不稳定']},
}, dry_run=False)

check('J2a 3 张图片归档完成', result['moved'] == 3, str(result['moved']))
check('J2b json 同步 3 个', result['json_moved'] == 3, str(result['json_moved']))
check('J2c json 无失败', result['json_failed'] == 0, str(result['json_failed_list']))
check('J2d good json 就位',
      os.path.isfile(os.path.join(JSN, 'good', good_json)),
      os.path.join(JSN, 'good', good_json))
check('J2e bad 单类别 json 就位',
      os.path.isfile(os.path.join(JSN, 'bad', 'blurry_image', bad_json)))
check('J2f bad 组合目录 json 就位',
      os.path.isfile(os.path.join(JSN, 'bad', 'blurry_image+unstable', combo_json)))
check('J2g 图片侧目录名与 json 侧一致',
      os.path.isdir(os.path.join(IMG, 'bad', 'blurry_image+unstable'))
      and os.path.isdir(os.path.join(JSN, 'bad', 'blurry_image+unstable')))
check('J2h json 已从顶层搬走',
      not os.path.isfile(os.path.join(JSN, good_json))
      and not os.path.isfile(os.path.join(JSN, bad_json))
      and not os.path.isfile(os.path.join(JSN, combo_json)))

# ---------- J4: 幂等 ----------
result2 = org.organize({
    good_img: {'label': '好图片', 'bad_categories': []},
    bad_img: {'label': '图像模糊', 'bad_categories': ['图像模糊']},
    combo_img: {'label': '图像模糊', 'bad_categories': ['图像模糊', '不稳定']},
}, dry_run=False)
check('J4a 重复归档 0 移动', result2['moved'] == 0, str(result2['moved']))
check('J4b 计入 already', result2['already'] == 3, str(result2['already']))
check('J4c 重复归档 json 不重复搬', result2['json_moved'] == 0,
      str(result2['json_moved']))
check('J4d json 仍在位', os.path.isfile(os.path.join(JSN, 'good', good_json)))

# ---------- J3: json 缺失不影响图片归档 ----------
orphan_img, _ = make_pair('s_orphan_001')
# 故意让 json"缺失"：用**重命名进回收夹**代替 os.remove（避开宿主
# safe-delete 钩子——同会话累计删除超阈值会拒绝后续删除并打死测试进程）。
TRASH = os.path.join(SBX, '_trash')
os.makedirs(TRASH, exist_ok=True)
os.rename(os.path.join(JSN, 's_orphan_001.json'),
          os.path.join(TRASH, 's_orphan_001.json'))
res3 = org.organize({orphan_img: {'label': '好图片', 'bad_categories': []}},
                    dry_run=False)
check('J3a 图片照常归档', res3['moved'] == 1, str(res3['moved']))
check('J3b 图片确实到 good/', os.path.isfile(os.path.join(IMG, 'good', orphan_img)))
check('J3c 记入 json_failed', res3['json_failed'] == 1, str(res3['json_failed_list']))
check('J3d 失败原因可读', '未找到' in res3['json_failed_list'][0][1],
      str(res3['json_failed_list']))

# ---------- J11: 顶层未归档 json 不受影响 ----------
stay_img, stay_json = make_pair('s_stay_001')
res4 = org.organize({stay_img: {'label': '不确定', 'bad_categories': []}},
                    dry_run=False)
check('J11a 不确定图片未移动', res4['moved'] == 0 and res4['skipped'] == 1)
check('J11b json 仍在顶层', os.path.isfile(os.path.join(JSN, stay_json)))
check('J11c 图片仍在顶层', os.path.isfile(os.path.join(IMG, stay_img)))

# ---------- J13: build_plan_text 不崩溃（曾因 json_moved 是 int 却 len() 而崩） ----------
# 背景：organize() 返回的 json_moved 是**整数计数**，明细列表在 json_moved_list。
# 曾误写成 len(result['json_moved']) → TypeError: object of type 'int' has no len()
# 导致归档完成后弹窗文本构建崩溃（用户实际报过）。
check('J13a json_moved 是整数计数（口径确认）',
      isinstance(result['json_moved'], int), type(result['json_moved']).__name__)
check('J13b json_moved_list 是列表',
      isinstance(result['json_moved_list'], list)
      and len(result['json_moved_list']) == result['json_moved'],
      '%s / %s' % (type(result['json_moved_list']).__name__,
                   len(result['json_moved_list'])))
plan_text = None
try:
    plan_text = org.build_plan_text(result)
except Exception as error:  # noqa: BLE001
    plan_text = 'ERROR: %s' % error
check('J13c build_plan_text 正常返回（不抛 TypeError）',
      plan_text is not None and not plan_text.startswith('ERROR'),
      str(plan_text)[:120])
check('J13d 文本含 json 同步行与实际数量',
      'json' in plan_text and str(result['json_moved']) in plan_text,
      str(plan_text)[:200])
check('J13e 每个目录分布行都在', plan_text.count('张') >= 3, str(plan_text)[:200])

# 空 json_moved 的分支（无 json 可搬）也不能崩
empty_result = dict(result)
empty_result['json_moved'] = 0
empty_result['json_moved_list'] = []
try:
    txt_empty = org.build_plan_text(empty_result)
    empty_ok = True
except Exception:  # noqa: BLE001
    empty_ok = False
check('J13f json_moved=0 时不输出该行且不崩', empty_ok)

# 兼容旧调用方：只有 json_moved_list、没有 json_moved 计数时也要能跑
legacy = dict(result)
legacy.pop('json_moved', None)
try:
    txt_legacy = org.build_plan_text(legacy)
    legacy_ok = 'json' in txt_legacy
except Exception:  # noqa: BLE001
    legacy_ok = False
check('J13g 只有 json_moved_list 时也能正常输出', legacy_ok)

# ---------- J6/J7/J8/J9/J10: DataLoader 侧 ----------
loader = DataLoader()
loader.image_dir = IMG
loader.json_dir = JSN

json_list = loader.load_json_file_list()
check('J6a load_json_file_list 含子目录（3 个已归档）',
      all(j in json_list for j in (good_json, bad_json, combo_json)),
      str(json_list))
check('J6b 含顶层未归档 json', stay_json in json_list, str(len(json_list)))

p1 = loader.find_json_path(good_json)
check('J7a find_json_path 找到子目录 json',
      p1 is not None and os.path.isfile(p1), str(p1))
check('J7b 路径确实在 good/ 下',
      p1 is not None and os.path.basename(os.path.dirname(p1)) == 'good', str(p1))
p2 = loader.find_json_path(stay_json)
check('J7c find_json_path 找到顶层 json',
      p2 is not None and os.path.dirname(p2) == JSN, str(p2))
check('J7d find_json_path 不存在返回 None',
      loader.find_json_path('nope_不存在.json') is None)

data = loader.load_json_data(bad_json)
check('J8a load_json_data 子目录 JSON 内容正确',
      isinstance(data, dict) and data.get('stem') == 's_bad_001', str(data))
check('J8b 缓存生效（二次调用同路径）',
      loader.find_json_path(good_json) == p1)

mapping = loader.build_image_json_mapping()
# 此刻沙盒状态：5 张图片（3 归档 + 1 无 json + 1 顶层未归档）
#                  4 个 json（3 在子目录 + 1 在顶层）
# s_orphan_001 的 json 被故意删除，因此映射应有 4 条（5 张图 - 1 张无 json）
check('J9a 映射 4 条（无 json 的那张天然不在映射内）', len(mapping) == 4, str(len(mapping)))
check('J9b _Z 图片名也精确匹配',
      mapping.get(good_img) == good_json,
      '%s -> %s' % (good_img, mapping.get(good_img)))
check('J9c 组合目录图片匹配正确', mapping.get(combo_img) == combo_json)
check('J9d 顶层未归档图片也在映射里', mapping.get(stay_img) == stay_json,
      str(mapping.get(stay_img)))

chain_ok = True
for img_name, json_name in mapping.items():
    if not loader.load_json_data(json_name):
        chain_ok = False
        break
check('J10 归档后 匹配→读取 全链路可用（训练/预测同款调用）', chain_ok)

# 归档的 3 张必须落在子目录，且都能读到内容
sub_ok = all(
    os.path.dirname(loader.find_json_path(j) or '') != JSN
    for j in (good_json, bad_json, combo_json))
check('J10b 3 个已归档 json 确实位于子目录', sub_ok)

# ---------- J5: 还原 ----------
restore_result = org.restore_from_folders()
check('J5a 图片还原 4 张', len(restore_result['restored']) == 4,
      str(len(restore_result['restored'])))
check('J5b json 同步还原', len(restore_result['json_restored']) == 3,
      str(restore_result['json_restored']))
check('J5c good json 回到顶层', os.path.isfile(os.path.join(JSN, good_json)))
check('J5d bad json 回到顶层', os.path.isfile(os.path.join(JSN, bad_json)))
check('J5e 组合 json 回到顶层', os.path.isfile(os.path.join(JSN, combo_json)))
check('J5f json 子目录已清空',
      not os.path.isdir(os.path.join(JSN, 'good'))
      or not os.listdir(os.path.join(JSN, 'good')),
      str(os.listdir(os.path.join(JSN, 'good'))
          if os.path.isdir(os.path.join(JSN, 'good')) else []))

# 还原后图片与 json 都在顶层 → 仍能全部匹配
mapping2 = loader.build_image_json_mapping()
check('J5g 还原后映射仍为 4 条', len(mapping2) == 4, str(len(mapping2)))
check('J5h 还原后 json 全部位于顶层',
      all(os.path.dirname(loader.find_json_path(j)) == JSN
          for j in mapping2.values()))

# ---------- J12: 目录级一一对应（6 组新图片归档 → 两侧数量必须相等） ----------
org2 = ImageOrganizer(IMG, JSN)
names = []
for i in range(6):
    img_n, json_n = make_pair('dir_%02d' % i)
    names.append((img_n, json_n))
org2.organize({n: {'label': '好图片', 'bad_categories': []} for n, _ in names},
              dry_run=False)
img_good = len([f for f in os.listdir(os.path.join(IMG, 'good'))])
json_good = len([f for f in os.listdir(os.path.join(JSN, 'good'))])
check('J12a good/ 图片与 json 数量一致', img_good == json_good,
      '图片 %d / json %d' % (img_good, json_good))
check('J12b 归档后映射为 10 条（11 张图 - 1 张无 json）', len(loader.build_image_json_mapping()) == 10,
      str(len(loader.build_image_json_mapping())))

print()
print('==== PASS %d / FAIL %d ====' % (PASS_COUNT[0], FAIL_COUNT[0]))
print('sandbox: %s' % SBX)
sys.exit(0 if FAIL_COUNT[0] == 0 else 1)
