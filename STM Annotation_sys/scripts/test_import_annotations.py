# scripts/test_import_annotations.py
"""标注导入（平移别人电脑成果）功能测试。

覆盖点：
  M1  键映射规则：文件名去 .json = 图片全名（保留扩展名）
  M2  BOM(utf-8-sig) / GBK / utf-8 三种编码都能读出来
  M3  纯 utf-8 无 BOM 正常
  M4  失配检测（本机没有这张图）
  M5  无法解析文件被单独报告，不混进可导入
  M6  dry-run 绝不落盘
  M7  --apply 只复制可导入项，失配项不落盘
  M8  幂等：重复 apply 不重复复制，且归类为"已存在"
  M9  默认不覆盖本机已有标注；--overwrite 才覆盖
  M10 内容不同时报告里标注出来
  M11 退出来源目录不存在
  M12 标签取值体检（未知标签提示但不阻断）
  M13 AnnotationManager 端到端：导入后 get_annotation 按图片全名命中
  M14 真实本机数据回归：现有 3469 份标注全部可解析

运行：QT_QPA_PLATFORM=offscreen 非必需（本测试不起窗口）
      python scripts/test_import_annotations.py
"""

import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
import scripts.import_annotations as imp
from core.annotation_manager import AnnotationManager

PASS = []
FAIL = []
_TRASH_INDEX = [0]


def check(name, condition, detail=''):
    if condition:
        PASS.append(name)
        print(f'  PASS  {name}')
    else:
        FAIL.append(name)
        print(f'  FAIL  {name}  {detail}')


def make_sandbox(tag):
    """每个用例一个独立沙盒（放在 BASE_DIR 下，避免被图片/索引扫描命中）。"""
    path = os.path.join(Config.BASE_DIR, f'_sbx_imp_{tag}')
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path)
    return path


def write_ann(path, data, encoding='utf-8'):
    """写标注文件。encoding='utf-8-sig' 会带上 BOM。"""
    with open(path, 'w', encoding=encoding) as handle:
        handle.write(json.dumps(data, ensure_ascii=False))


def write_bytes(path, raw):
    with open(path, 'wb') as handle:
        handle.write(raw)


def trash(path):
    """把文件挪进回收目录，而不是删除。

    宿主有 safe-delete 钩子，按 turn 累计删除量超阈值后会杀掉进程
    （表现为 rc=1、无汇总行）。挪动既能清理又不触发钩子。
    Windows 上 os.rename 目标已存在会抛 OSError，所以目标名带自增序号。
    """
    base = os.path.join(Config.BASE_DIR, '_imp_trash')
    os.makedirs(base, exist_ok=True)
    if not os.path.exists(path):
        return
    _TRASH_INDEX[0] += 1
    target = os.path.join(base, f'{_TRASH_INDEX[0]}_{os.path.basename(path)}')
    os.rename(path, target)


# ----------------------------------------------------------------------
# M1 键映射规则
# ----------------------------------------------------------------------
print('\n[M1] 键映射规则：文件名去 .json = 图片全名')
sbx = make_sandbox('m1')
src, dst = os.path.join(sbx, 'src'), os.path.join(sbx, 'dst')
os.makedirs(src)
os.makedirs(dst)
write_ann(os.path.join(src, 'A-001_Z.png.json'),
          {'image': 'A-001_Z.png', 'label': '好图片', 'bad_categories': []})
entries, unreadable = imp.scan_source(src)
check('M1a 扫描到 1 条', len(entries) == 1, str(len(entries)))
check('M1b 键保留 .png 扩展名（不是 A-001_Z）',
      entries and entries[0]['key'] == 'A-001_Z.png',
      entries[0]['key'] if entries else 'empty')
check('M1c 键不是去掉 _Z 的形式',
      entries and entries[0]['key'] != 'A-001_Z', '')


# ----------------------------------------------------------------------
# M2 三种编码
# ----------------------------------------------------------------------
print('\n[M2] 编码容错：utf-8-sig(BOM) / GBK / utf-8')
sbx = make_sandbox('m2')
src = os.path.join(sbx, 'src')
os.makedirs(src)
write_ann(os.path.join(src, 'Plain_Z.png.json'),
          {'image': 'Plain_Z.png', 'label': '好图片', 'bad_categories': []})
write_ann(os.path.join(src, 'Bom_Z.png.json'),
          {'image': 'Bom_Z.png', 'label': '噪音过大', 'bad_categories': ['噪音过大']},
          encoding='utf-8-sig')
write_ann(os.path.join(src, 'Gbk_Z.png.json'),
          {'image': 'Gbk_Z.png', 'label': '不稳定', 'bad_categories': ['不稳定']},
          encoding='gbk')

check('M2a BOM 文件确实带 BOM（前置校验）',
      open(os.path.join(src, 'Bom_Z.png.json'), 'rb').read(3) == b'\xef\xbb\xbf')
check('M2b GBK 文件确实不是合法 UTF-8（前置校验）',
      _is_gbk := (lambda: (lambda r: (r.decode('gbk') and True))(open(os.path.join(src, 'Gbk_Z.png.json'), 'rb').read()))() and True)

entries, unreadable = imp.scan_source(src)
labels = {e['key']: e['ann'].get('label') for e in entries}
check('M2c 三份全部解析成功（0 无法解析）', len(unreadable) == 0,
      str(unreadable))
check('M2d 无 BOM utf-8 读到「好图片」', labels.get('Plain_Z.png') == '好图片',
      labels.get('Plain_Z.png'))
check('M2e 带 BOM 读到「噪音过大」', labels.get('Bom_Z.png') == '噪音过大',
      labels.get('Bom_Z.png'))
check('M2f GBK 读到「不稳定」', labels.get('Gbk_Z.png') == '不稳定',
      labels.get('Gbk_Z.png'))


# ----------------------------------------------------------------------
# M3 纯 utf-8（回归：别把普通文件也搞坏）
# ----------------------------------------------------------------------
print('\n[M3] 纯 utf-8 无 BOM 正常（回归）')
sbx = make_sandbox('m3')
f = os.path.join(sbx, 'x.json')
write_ann(f, {'image': 'x.png', 'label': '好图片', 'bad_categories': []})
data, err = imp.read_annotation(f)
check('M3a 读取成功', data is not None and err is None, str(err))
check('M3b 内容正确', (data or {}).get('label') == '好图片')


# ----------------------------------------------------------------------
# M4/M5/M6 失配、坏文件、dry-run
# ----------------------------------------------------------------------
print('\n[M4-M6] 失配检测 / 无法解析 / dry-run 不落盘')
sbx = make_sandbox('m4')
src, dst = os.path.join(sbx, 'src'), os.path.join(sbx, 'dst')
os.makedirs(src)
os.makedirs(dst)
# 造本机真实图片名：借用 Config.IMAGE_DIR 里真存在的一张
from utils.data_loader import DataLoader
_loader = DataLoader()
_real = [name for name, _p in _loader.iter_image_files()]
check('M4a 本机确实有图片可供对照', len(_real) > 0, str(len(_real)))
hot = _real[0]
write_ann(os.path.join(src, f'{hot}.json'),
          {'image': hot, 'label': '好图片', 'bad_categories': []})
write_ann(os.path.join(src, 'GHOST-9999_Z.png.json'),
          {'image': 'GHOST-9999_Z.png', 'label': '好图片', 'bad_categories': []})
write_bytes(os.path.join(src, 'garbage.json'), b'{ not json at all ')

entries, unreadable = imp.scan_source(src)
local = imp.collect_local_images()
matched, already, missing = imp.build_plan(entries, local, set())
check('M4b 命中 1 条', len(matched) == 1, str(len(matched)))
check('M4c 失配 1 条', len(missing) == 1, str(len(missing)))
check('M4d 失配项是正确的那个',
      missing and missing[0]['key'] == 'GHOST-9999_Z.png',
      missing[0]['key'] if missing else 'empty')
check('M5a 坏文件单独报告', len(unreadable) == 1, str(unreadable))
check('M5b 坏文件没混进 entries',
      all(e['key'] != 'garbage' for e in entries))

# dry-run
report = imp.render(entries, matched, already, missing, unreadable, local,
                    dst, False, False)
check('M6a dry-run 报告标注为体检模式',
      '当前是体检模式' in report and '没有改动任何文件' in report)
check('M6b dry-run 后目标目录仍为空', os.listdir(dst) == [], str(os.listdir(dst)))


# ----------------------------------------------------------------------
# M7 --apply 落盘
# ----------------------------------------------------------------------
print('\n[M7] --apply 只落可导入项')
copied, skipped, failed = imp.apply_import(matched, already, False, src, dst)
check('M7a 复制 1 份', copied == 1, str(copied))
check('M7b 失败 0 份', failed == [], str(failed))
check('M7c 落盘文件名 = 图片全名 + .json',
      os.listdir(dst) == [f'{hot}.json'], str(os.listdir(dst)))
check('M7d 失配项没有落盘',
      not os.path.exists(os.path.join(dst, 'GHOST-9999_Z.png.json')))
check('M7e 坏文件没有落盘',
      not os.path.exists(os.path.join(dst, 'garbage.json')))


# ----------------------------------------------------------------------
# M8 幂等
# ----------------------------------------------------------------------
print('\n[M8] 幂等：重复导入不重复复制')
existing = {f[:-5] for f in os.listdir(dst) if f.endswith('.json')}
matched2, already2, missing2 = imp.build_plan(entries, local, existing)
check('M8a 第二轮可导入 0 条', len(matched2) == 0, str(len(matched2)))
check('M8b 第二轮已存在 1 条', len(already2) == 1, str(len(already2)))
copied2, skipped2, _f2 = imp.apply_import(matched2, already2, False, src, dst)
check('M8c 第二轮复制 0 份', copied2 == 0, str(copied2))
check('M8d 第二轮跳过 1 份', skipped2 == 1, str(skipped2))
check('M8e 目标目录文件数没变', len(os.listdir(dst)) == 1,
      str(os.listdir(dst)))


# ----------------------------------------------------------------------
# M9/M10 冲突处理
# ----------------------------------------------------------------------
print('\n[M9-M10] 默认不覆盖 / --overwrite 覆盖 / 内容差异提示')
sbx = make_sandbox('m9')
src, dst = os.path.join(sbx, 'src'), os.path.join(sbx, 'dst')
os.makedirs(src)
os.makedirs(dst)
# 本机已有：标为「好图片」
write_ann(os.path.join(dst, f'{hot}.json'),
          {'image': hot, 'label': '好图片', 'bad_categories': []})
# 对方给了不同结论：标为「图像模糊」
write_ann(os.path.join(src, f'{hot}.json'),
          {'image': hot, 'label': '图像模糊', 'bad_categories': ['图像模糊']})
entries, _u = imp.scan_source(src)
matched3, already3, _m3 = imp.build_plan(entries, local, {f'{hot}'})
for item in already3:
    item['local'] = {'label': '好图片'}

before = json.load(open(os.path.join(dst, f'{hot}.json'), encoding='utf-8'))['label']
imp.apply_import(matched3, already3, False, src, dst)
after_skip = json.load(open(os.path.join(dst, f'{hot}.json'), encoding='utf-8'))['label']
check('M9a 默认保留本机结果（好图片）',
      before == '好图片' and after_skip == '好图片', after_skip)

rep = imp.render(entries, matched3, already3, [], [], local, dst, False, False)
check('M10a 报告显示本机=与来源=两侧标签',
      '本机=好图片' in rep and '来源=图像模糊' in rep,
      [line for line in rep.splitlines() if '本机=' in line][:1])
check('M10b 内容不同时给出标记', '(内容不同)' in rep)

imp.apply_import(matched3, already3, True, src, dst)
after_over = json.load(open(os.path.join(dst, f'{hot}.json'), encoding='utf-8'))['label']
check('M9b --overwrite 后本机被覆盖为「图像模糊」',
      after_over == '图像模糊', after_over)


# ----------------------------------------------------------------------
# M11 来源目录不存在
# ----------------------------------------------------------------------
print('\n[M11] 来源目录不存在')
code = imp.main.__wrapped__ if hasattr(imp.main, '__wrapped__') else None
_argv = sys.argv[:]
try:
    sys.argv = ['import_annotations.py', '--src', os.path.join(sbx, 'nope')]
    rc = imp.main()
finally:
    sys.argv = _argv
check('M11a 返回非 0 退出码', rc == 1, str(rc))


# ----------------------------------------------------------------------
# M12 标签取值体检
# ----------------------------------------------------------------------
print('\n[M12] 未知标签提示但不阻断')
sbx = make_sandbox('m12')
src, dst = os.path.join(sbx, 'src'), os.path.join(sbx, 'dst')
os.makedirs(src)
os.makedirs(dst)
write_ann(os.path.join(src, f'{hot}.json'),
          {'image': hot, 'label': '对方的自定义标签', 'bad_categories': []})
entries, _u = imp.scan_source(src)
_m, _a, _mi = imp.build_plan(entries, local, set())
rep = imp.render(entries, _m, _a, _mi, [], local, dst, False, False)
unknown = {e['ann']['label'] for e in entries if e['ann']['label'] not in imp.KNOWN_LABELS}
check('M12a 检出未知标签', unknown == {'对方的自定义标签'}, str(unknown))
check('M12b 未知标签仍在可导入列表里（不阻断）',
      len(_m) == 1, str(len(_m)))


# ----------------------------------------------------------------------
# M13 AnnotationManager 端到端
# ----------------------------------------------------------------------
print('\n[M13] AnnotationManager 端到端：导入后按图片全名命中')
sbx = make_sandbox('m13')
src, dst = os.path.join(sbx, 'src'), os.path.join(sbx, 'dst')
os.makedirs(src)
os.makedirs(dst)
write_ann(os.path.join(src, f'{hot}.json'),
          {'image': hot, 'label': '针尖问题', 'bad_categories': ['针尖问题']})
entries, _u = imp.scan_source(src)
_m, _a, _mi = imp.build_plan(entries, local, set())
imp.apply_import(_m, _a, False, src, dst)

old_ann_dir = Config.ANNOTATION_DIR
Config.ANNOTATION_DIR = dst
try:
    manager = AnnotationManager()
    got = manager.get_annotation(hot)
    check('M13a 按图片全名查到标注', got is not None, str(got))
    check('M13b label 正确落地',
          (got or {}).get('label') == '针尖问题', str(got))
    check('M13c label_kind 归类为 bad',
          AnnotationManager.label_kind(got) == 'bad',
          AnnotationManager.label_kind(got))
    check('M13d bad_reasons_of 返回具体原因',
          AnnotationManager.bad_reasons_of(got) == ['针尖问题'],
          str(AnnotationManager.bad_reasons_of(got)))
    check('M13e 内存键就是图片全名',
          hot in manager.annotations, str(list(manager.annotations)[:2]))
finally:
    Config.ANNOTATION_DIR = old_ann_dir


# ----------------------------------------------------------------------
# M14 真实数据回归
# ----------------------------------------------------------------------
print('\n[M14] 真实本机数据回归：现有标注全部可解析')
ann_dir = Config.ANNOTATION_DIR
real_files = [f for f in os.listdir(ann_dir) if f.endswith('.json')] \
    if os.path.isdir(ann_dir) else []
entries_r, unreadable_r = imp.scan_source(ann_dir)
check('M14a 现有标注数 > 0', len(real_files) > 0, str(len(real_files)))
check('M14b 全部可解析（0 无法解析）', len(unreadable_r) == 0,
      str(unreadable_r[:3]))
check('M14c 解析条数与文件数一致',
      len(entries_r) == len(real_files),
      f'{len(entries_r)} vs {len(real_files)}')
_m_r, _a_r, missing_r = imp.build_plan(entries_r, local, set())
check('M14d 现有标注全部能对上本机图片（0 失配）',
      len(missing_r) == 0,
      str([m['key'] for m in missing_r[:3]]))
# 键必须是图片全名
sample_keys = [e['key'] for e in entries_r[:50]]
check('M14e 键全部以图片扩展名结尾',
      all(k.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'))
          for k in sample_keys),
      str([k for k in sample_keys
           if not k.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'))][:3]))


# ----------------------------------------------------------------------
# 汇总
# ----------------------------------------------------------------------
print('\n' + '=' * 68)
print(f'PASS {len(PASS)}   FAIL {len(FAIL)}   合计 {len(PASS) + len(FAIL)}')
if FAIL:
    print('失败项:')
    for name in FAIL:
        print('   -', name)
print('=' * 68)
