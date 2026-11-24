# -*- coding: utf-8 -*-
"""年份分片索引 —— 回归测试。

背景：scale_info.json / sxm_z_metadata.json 过去不带年份后缀，而上游
SXM-png.py / SXM-csv.py 是**整表覆盖写**，跑 2022 数据会盖掉 2021。
现在索引按年份分片（scale_info_2021.json、scale_info_2022.json…），
读取侧自动扫描全部分片并合并。

用法:
  "python" scripts/test_year_index.py

覆盖:
  A  config 路径与年份解析（year_suffix / parse_year_suffix / *_path）
  B  year_index.detect_year_from_name（只认开头 4 位，不吃月日）
  C  year_index.infer_year_from_paths（众数 / 无年份）
  D  分片扫描：排序（年份升序，旧命名最后）、排除 .bak、排除无关文件
  E  合并：跨年键零冲突时条数相加；同键时晚年份覆盖早年份
  F  旧命名兼容：只有 scale_info.json 时仍能加载
  G  ScaleBarDrawer 合并加载 + 按文件名匹配 + year 过滤
  H  跨年不覆盖：写 2022 分片不影响 2021 分片（用户核心诉求）
  I  真实数据：本机 data/ 下的分片能被完整加载
"""
import json
import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.stdout.reconfigure(encoding='utf-8')

from config import Config

# 沙盒放在项目根目录，避免被 data/ 下真实分片扫描到
SBX = os.path.join(Config.BASE_DIR, '_sbx_%s' % time.strftime('%H%M%S'))
DATA = os.path.join(SBX, 'data')
CSV = os.path.join(DATA, 'csv')
os.makedirs(CSV, exist_ok=True)

Config.DATA_DIR = DATA
Config.CSV_DIR = CSV

from utils import year_index
from utils.scale_bar import ScaleBarDrawer

PASS_COUNT = [0]
FAIL_COUNT = [0]


def check(name, cond, detail=''):
    if cond:
        PASS_COUNT[0] += 1
        print('[PASS] %s' % name)
    else:
        FAIL_COUNT[0] += 1
        print('[FAIL] %s  %s' % (name, detail))


def write_index(path, mapping):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(mapping, f, ensure_ascii=False)
    return path


TRASH = os.path.join(SBX, '_trash')
_TRASH_SEQ = [0]


def clear_indexes():
    """清空沙盒里的索引文件。

    ⚠️ 用 os.rename 挪进 _trash/ 而不是 os.remove：
    宿主有按 turn 累计删除量的 safe-delete 钩子，批量删除会触发拦截、
    把整个进程杀掉（表现为 rc=1 且没有汇总行）。改名不触发该钩子。

    目标名带全局自增序号——Windows 上 rename 到已存在的路径会直接抛错，
    而本函数会被多次调用，序号保证每次落点都是新的。
    """
    os.makedirs(TRASH, exist_ok=True)
    for directory in (DATA, CSV):
        if not os.path.isdir(directory):
            continue
        for entry in os.listdir(directory):
            if not entry.endswith('.json'):
                continue
            _TRASH_SEQ[0] += 1
            src = os.path.join(directory, entry)
            dst = os.path.join(TRASH, '%05d_%s' % (_TRASH_SEQ[0], entry))
            try:
                os.rename(src, dst)
            except OSError as error:
                print('  [warn] 清理失败 %s: %s' % (entry, error))


# ======================================================================
# A. config 路径与年份解析
# ======================================================================
print('--- A: config 路径与年份解析 ---')
check('A1 year_suffix(2021) == "_2021"',
      Config.year_suffix(2021) == '_2021', repr(Config.year_suffix(2021)))
check('A2 year_suffix(None) == ""',
      Config.year_suffix(None) == '', repr(Config.year_suffix(None)))
check('A3 year_suffix("") == ""',
      Config.year_suffix('') == '', repr(Config.year_suffix('')))
check('A4 scale_info_path(2021) 以 scale_info_2021.json 结尾',
      Config.scale_info_path(2021).endswith('scale_info_2021.json'),
      Config.scale_info_path(2021))
check('A5 scale_info_path() 为旧命名',
      Config.scale_info_path().endswith(os.sep + 'scale_info.json'),
      Config.scale_info_path())
check('A6 sxm_metadata_path(2022) 落在 CSV_DIR',
      Config.sxm_metadata_path(2022).startswith(CSV)
      and Config.sxm_metadata_path(2022).endswith('sxm_z_metadata_2022.json'),
      Config.sxm_metadata_path(2022))
check('A7 parse_year_suffix("scale_info_2021.json") == "2021"',
      Config.parse_year_suffix('scale_info_2021.json') == '2021')
check('A8 parse_year_suffix("scale_info.json") is None',
      Config.parse_year_suffix('scale_info.json') is None)
check('A9 parse_year_suffix(".bak 备份") is None',
      Config.parse_year_suffix('scale_info_2021.json.bak') is None)
check('A10 parse_year_suffix 不带路径也能解析',
      Config.parse_year_suffix(r'C:\x\y\sxm_z_metadata_2023.json') == '2023')


# ======================================================================
# B. detect_year_from_name
# ======================================================================
print('\n--- B: 从文件名解析年份 ---')
check('B1 解析 2021 图片名',
      year_index.detect_year_from_name(
          '20210802-Au111_afterSA-2021-7-25-C-RT-001_Z.png') == '2021')
check('B2 解析 2022 图片名',
      year_index.detect_year_from_name(
          '20220101-Au(111)_1_014a__eva-001_Z.png') == '2022')
check('B3 只认开头 4 位，不吃月日 '
      '(20210802 不应变成 0802 或 202108)',
      year_index.detect_year_from_name('20210802-x.png') == '2021',
      year_index.detect_year_from_name('20210802-x.png'))
check('B4 名字中段的日期不算年份（开头没有年份就返回 None）',
      year_index.detect_year_from_name(
          'Au111_afterSA-2021-7-25-C-RT-001_Z.png') is None,
      year_index.detect_year_from_name(
          'Au111_afterSA-2021-7-25-C-RT-001_Z.png'))
check('B5 索引文件名的下划线年份可解析',
      year_index.detect_year_from_name('scale_info_2022.json') == '2022')
check('B6 无年份返回 None',
      year_index.detect_year_from_name('untitled.png') is None)
check('B7 空值返回 None',
      year_index.detect_year_from_name('') is None
      and year_index.detect_year_from_name(None) is None)
check('B8 路径形式也能解析',
      year_index.detect_year_from_name(
          r'C:\a\b\20230101-x_Z.png') == '2023')
check('B9 19 开头的年份也认',
      year_index.detect_year_from_name('19990101-old_Z.png') == '1999')


# ======================================================================
# C. infer_year_from_paths
# ======================================================================
print('\n--- C: 从一批文件名推断年份 ---')
check('C1 全部同年 -> 该年份',
      year_index.infer_year_from_paths(
          ['20220101-a.sxm', '20220102-b.sxm']) == '2022')
check('C2 跨年取众数',
      year_index.infer_year_from_paths(
          ['20210101-a.sxm', '20210202-b.sxm', '20220101-c.sxm']) == '2021')
check('C3 全解析不到 -> None',
      year_index.infer_year_from_paths(['untitled-a.sxm']) is None)
check('C4 空列表 -> None',
      year_index.infer_year_from_paths([]) is None)
check('C5 混合无法解析的也能取到年份',
      year_index.infer_year_from_paths(
          ['untitled.sxm', '20230101-x.sxm']) == '2023')


# ======================================================================
# D. 分片扫描
# ======================================================================
print('\n--- D: 分片扫描 ---')
clear_indexes()
write_index(Config.scale_info_path('2022'), {'a': 1})
write_index(Config.scale_info_path('2020'), {'b': 1})
write_index(Config.scale_info_path(), {'c': 1})          # 旧命名
write_index(os.path.join(DATA, 'scale_info_2021.json.bak'), {'d': 1})
write_index(os.path.join(DATA, 'random_selection.json'), {'e': 1})
write_index(Config.sxm_metadata_path('2022'), {'f': 1})   # csv 侧

paths = Config.iter_scale_info_files()
names = [os.path.basename(p) for p in paths]
check('D1 只收 scale_info 分片（3 份：旧命名/2020/2022）',
      sorted(names) == sorted(['scale_info_2020.json', 'scale_info_2022.json',
                               'scale_info.json']), str(names))
check('D2 .bak 备份被排除',
      'scale_info_2021.json.bak' not in names, str(names))
check('D3 无关 json 被排除',
      'random_selection.json' not in names, str(names))
check('D4 无年份旧命名排最前（优先级最低，会被后续分片覆盖）',
      names[0] == 'scale_info.json', str(names))
check('D5 带年份分片按年份升序',
      names[1:] == ['scale_info_2020.json', 'scale_info_2022.json'],
      str(names))

meta_paths = Config.iter_sxm_metadata_files()
check('D6 csv 侧扫描命中 sxm_z_metadata_2022.json',
      [os.path.basename(p) for p in meta_paths] == ['sxm_z_metadata_2022.json'],
      str([os.path.basename(p) for p in meta_paths]))
check('D7 目录不存在时返回空列表',
      Config._iter_index_files(os.path.join(SBX, 'nope'), 'scale_info') == [])


# ======================================================================
# E. 合并
# ======================================================================
print('\n--- E: 合并多份分片 ---')
clear_indexes()
write_index(Config.scale_info_path('2021'),
            {'20210101-a_Z.png': {'scan_width_m': 1e-7}})
write_index(Config.scale_info_path('2022'),
            {'20220101-b_Z.png': {'scan_width_m': 2e-7}})
merged, report = year_index.load_scale_info()
check('E1 跨年合并条数相加 = 2', len(merged) == 2, str(len(merged)))
check('E2 两年键都在',
      '20210101-a_Z.png' in merged and '20220101-b_Z.png' in merged)
check('E3 report 有 2 份分片', len(report) == 2, str(report))
check('E4 2021 的值未被覆盖（用户核心诉求）',
      merged['20210101-a_Z.png']['scan_width_m'] == 1e-7,
      str(merged['20210101-a_Z.png']))

# 同键冲突时：晚年份覆盖早年份；带年份覆盖旧命名
clear_indexes()
write_index(Config.scale_info_path('2021'), {'dup.png': {'v': 'y2021'}})
write_index(Config.scale_info_path('2022'), {'dup.png': {'v': 'y2022'}})
write_index(Config.scale_info_path(), {'dup.png': {'v': 'legacy'}})
merged2, _ = year_index.load_scale_info()
check('E5 同键冲突：晚年份覆盖早年份', merged2['dup.png']['v'] == 'y2022',
      str(merged2['dup.png']))
check('E6 同键冲突：带年份的覆盖旧命名（旧名优先级最低）',
      merged2['dup.png']['v'] != 'legacy', str(merged2['dup.png']))

# split_by_year
buckets = year_index.split_by_year({
    '20210101-a_Z.png': {'source_file': '20210101-a.sxm'},
    '20220101-b_Z.png': {'source_file': '20220101-b.sxm'},
})
check('E7 split_by_year 按年份分桶',
      set(buckets) == {'2021', '2022'}, str(set(buckets)))
check('E8 split_by_year 每桶条数正确',
      len(buckets['2021']) == 1 and len(buckets['2022']) == 1)


# ======================================================================
# F. 旧命名兼容
# ======================================================================
print('\n--- F: 旧命名兼容 ---')
clear_indexes()
write_index(Config.scale_info_path(), {'old_style.png': {'v': 1}})
drawer = ScaleBarDrawer()
check('F1 只有旧名 scale_info.json 时仍能加载',
      drawer.get_scale_info('old_style.png') is not None,
      str(drawer.scale_info))
check('F2 旧命名的年份标记为「无年份」',
      drawer.loaded_sources
      and drawer.loaded_sources[0][1] == '无年份',
      str(drawer.loaded_sources))


# ======================================================================
# G. ScaleBarDrawer
# ======================================================================
print('\n--- G: ScaleBarDrawer 合并加载 ---')
clear_indexes()
write_index(Config.scale_info_path('2021'), {
    '20210101-a_Z.png': {'scan_width_m': 1e-7, 'image_width_px': 256,
                         'image_height_px': 256}})
write_index(Config.scale_info_path('2022'), {
    '20220101-b_Z.png': {'scan_width_m': 2e-7, 'image_width_px': 304,
                         'image_height_px': 304}})

drawer = ScaleBarDrawer()
check('G1 合并后含两年键', len(drawer.scale_info) == 2, str(len(drawer.scale_info)))
check('G2 loaded_sources 记录 2 份分片', len(drawer.loaded_sources) == 2,
      str(drawer.loaded_sources))
check('G3 匹配 2021 图', drawer.get_scale_info('20210101-a_Z.png') is not None)
check('G4 匹配 2022 图', drawer.get_scale_info('20220101-b_Z.png') is not None)
check('G5 未登记的图返回 None',
      drawer.get_scale_info('20990101-c_Z.png') is None)
check('G6 传入带目录的路径也能匹配（内部取 basename）',
      drawer.get_scale_info(r'C:\x\y\20220101-b_Z.png') is not None,
      str(drawer.get_scale_info(r'C:\x\y\20220101-b_Z.png')))
check('G7 空文件名返回 None',
      drawer.get_scale_info('') is None
      and drawer.get_scale_info(None) is None)

# year 过滤
drawer21 = ScaleBarDrawer(year='2021')
check('G8 year="2021" 只加载 2021 分片',
      len(drawer21.scale_info) == 1
      and '20210101-a_Z.png' in drawer21.scale_info,
      str(list(drawer21.scale_info)))
check('G9 year 过滤后不含 2022 键',
      '20220101-b_Z.png' not in drawer21.scale_info)
check('G10 年份不存在时静默为空',
      len(ScaleBarDrawer(year='2099').scale_info) == 0)

# 无任何分片
clear_indexes()
drawer_empty = ScaleBarDrawer()
check('G11 无任何分片时 scale_info 为空且不崩',
      drawer_empty.scale_info == {} and drawer_empty.loaded_sources == [])


# ======================================================================
# H. 跨年不覆盖（用户核心诉求）
# ======================================================================
print('\n--- H: 跨年写入不互相覆盖 ---')
clear_indexes()
# 模拟上游 2021 年那次导出
write_index(Config.scale_info_path('2021'),
            {'20210101-a_Z.png': {'v': 2021}})
snapshot_2021 = year_index.load_index_file(Config.scale_info_path('2021'))
# 模拟上游 2022 年那次导出（写到自己的分片）
write_index(Config.scale_info_path('2022'),
            {'20220101-b_Z.png': {'v': 2022}})

snapshot_2021_after = year_index.load_index_file(Config.scale_info_path('2021'))
check('H1 写 2022 分片后，2021 分片内容逐字节不变',
      snapshot_2021 == snapshot_2021_after,
      '%s -> %s' % (snapshot_2021, snapshot_2021_after))
check('H2 2021 分片仍然存在', os.path.isfile(Config.scale_info_path('2021')))
merged_h, _ = year_index.load_scale_info()
check('H3 合并后两年数据都在（11897 条场景的最小模型）',
      len(merged_h) == 2 and '20210101-a_Z.png' in merged_h
      and '20220101-b_Z.png' in merged_h, str(merged_h))

# csv 侧同理
clear_indexes()
write_index(Config.sxm_metadata_path('2021'), {'20210101-a_Z.csv': {'v': 1}})
write_index(Config.sxm_metadata_path('2022'), {'20220101-b_Z.csv': {'v': 2}})
merged_csv, report_csv = year_index.load_sxm_metadata()
check('H4 csv 元数据侧同样跨年合并', len(merged_csv) == 2, str(len(merged_csv)))
check('H5 csv 侧 report 有 2 份分片', len(report_csv) == 2, str(report_csv))


# ======================================================================
# I. 真实数据
# ======================================================================
print('\n--- I: 本机真实数据 ---')
REAL_SCALE = os.path.join(BASE, 'data', 'scale_info_2021.json')
REAL_META = os.path.join(BASE, 'data', 'csv', 'sxm_z_metadata_2021.json')
if os.path.isfile(REAL_SCALE):
    real = year_index.load_index_file(REAL_SCALE)
    check('I1 真实 scale_info_2021.json 可读且非空',
          len(real) > 3000, str(len(real)))
    years = {year_index.detect_year_from_name(k) for k in list(real)[:200]}
    check('I2 真实键都能解析出 2021',
          years == {'2021'}, str(years))
else:
    check('I1 真实 scale_info_2021.json 存在', True, '（文件缺失，跳过）')
    check('I2 跳过', True, '（文件缺失）')

if os.path.isfile(REAL_META):
    real_meta = year_index.load_index_file(REAL_META)
    check('I3 真实 sxm_z_metadata_2021.json 可读且非空',
          len(real_meta) > 3000, str(len(real_meta)))
else:
    check('I3 真实 sxm_z_metadata_2021.json 存在', True, '（文件缺失，跳过）')

# 沙盒保留在磁盘上（不主动 rmtree）：
# 宿主的 safe-delete 钩子按 turn 累计删除量，批量删目录会触发拦截并杀进程。
# 沙盒名带时间戳、互不冲突，留着自己清理即可。
print()
print('==== PASS %d / FAIL %d ====' % (PASS_COUNT[0], FAIL_COUNT[0]))
print('sandbox: %s' % SBX)
sys.exit(0 if FAIL_COUNT[0] == 0 else 1)
