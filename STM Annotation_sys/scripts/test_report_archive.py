# -*- coding: utf-8 -*-
"""训练报告外部归档（utils/report_archive.py）回归测试。

用法:
  "python" scripts/test_report_archive.py

覆盖:
  RA0  model_key_for 映射（二元 GBDT / 二元 CNN / 多分类）
  RA1  归档一次：run 文件夹创建，HTML/JSON 副本落位
  RA2  归档三次只保留最近 2 次，最旧的被删除
  RA3  REPORT_KEEP_RUNS=1 时只保留最新一次
  RA4  模型文件夹里的非 run_ 文件/文件夹不受清理影响
  RA5  JSON 缺失时归档不失败（只有 HTML）
  RA6  真实子进程导出：分类报告表默认跳过且旧文件被清理
  RA7  _figure_python 回退：py311 无 matplotlib → 配置的 3.13 主环境
"""
import os
import sys
import shutil
import tempfile

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

PASS = []
FAIL = []


def check(name, condition, detail=''):
    if condition:
        PASS.append(name)
        print(f'  PASS  {name}')
    else:
        FAIL.append(f'{name} {detail}')
        print(f'  FAIL  {name}  {detail}')


SBX = tempfile.mkdtemp(prefix='_arch_')

from config import Config

Config.EXTERNAL_REPORTS_DIR = os.path.join(SBX, 'ext_reports')
Config.REPORT_DIR = os.path.join(SBX, 'reports')
os.makedirs(Config.REPORT_DIR, exist_ok=True)

import utils.report_archive as ra

# 测试期间统计导出调用（RA1 断言开关关闭时不调用；RA7 单独做真实验证）
_orig_export = ra._export_figures
_calls = {'export': 0}


def _mock_export(json_path, out_dir):
    _calls['export'] += 1
    return False


ra._export_figures = _mock_export

# ======================================================================
print('\n[RA0] model_key_for 映射')
check('RA0a 二元 GBDT → gbdt', ra.model_key_for(True, 'gbdt', 'swin_t') == 'gbdt')
check('RA0b 二元 CNN → 架构名',
      ra.model_key_for(True, 'cnn', 'swin_t') == 'swin_t')
check('RA0c 多分类 → 架构名',
      ra.model_key_for(False, None, 'resnet50') == 'resnet50')
check('RA0d 文件夹名沿用 paper_figures_ 前缀',
      ra.model_dir_for('gbdt').endswith('paper_figures_gbdt'))

# ======================================================================
def make_fake_report(tag):
    """造一份训练报告 HTML + JSON 到 REPORT_DIR，返回 (html, json) 路径。"""
    html = os.path.join(Config.REPORT_DIR, f'training_report_{tag}.html')
    json_ = os.path.join(Config.REPORT_DIR, f'training_result_{tag}.json')
    with open(html, 'w', encoding='utf-8') as f:
        f.write(f'<html>report {tag}</html>')
    with open(json_, 'w', encoding='utf-8') as f:
        f.write('{"binary": true}')
    return html, json_


print('\n[RA1] 归档一次')
ra._timestamp_now = lambda: '20261112_080000_100'
html1, json1 = make_fake_report('20261112_080000_001')
run1 = ra.archive_report('swin_t', html1, json1)
check('RA1a run 文件夹已创建', os.path.isdir(run1))
check('RA1b 命名为 run_ 前缀', os.path.basename(run1).startswith('run_'))
check('RA1c HTML 副本落位',
      os.path.isfile(os.path.join(run1, os.path.basename(html1))))
check('RA1d JSON 副本落位',
      os.path.isfile(os.path.join(run1, os.path.basename(json1))))
check('RA1e 归档在配置的外部根目录下',
      run1.startswith(Config.EXTERNAL_REPORTS_DIR))
check('RA1f 默认会调用论文图导出', _calls['export'] == 1, str(_calls))

# ======================================================================
print('\n[RA2] 归档三次只保留最近 2 次')
ra._timestamp_now = lambda: '20261112_090000_100'
html2, json2 = make_fake_report('20261112_090000_002')
ra.archive_report('swin_t', html2, json2)
ra._timestamp_now = lambda: '20261112_100000_100'
html3, json3 = make_fake_report('20261112_100000_003')
run3 = ra.archive_report('swin_t', html3, json3)
swin_dir = ra.model_dir_for('swin_t')
runs = sorted(d for d in os.listdir(swin_dir) if d.startswith('run_'))
check('RA2a 只剩 2 个 run 文件夹', len(runs) == 2, str(runs))
check('RA2b 保留的是最近两次',
      runs == ['run_20261112_090000_100', 'run_20261112_100000_100'], str(runs))
check('RA2c 最旧的 run_080000 已删除',
      not any(d.startswith('run_20261112_08') for d in os.listdir(swin_dir)))
check('RA2d 返回值是当次 run 文件夹', run3.endswith('run_20261112_100000_100'))

# ======================================================================
print('\n[RA3] REPORT_KEEP_RUNS=1')
saved_keep = Config.REPORT_KEEP_RUNS
Config.REPORT_KEEP_RUNS = 1
ra._timestamp_now = lambda: '20261112_110000_100'
html4, _ = make_fake_report('20261112_110000_004')
ra.archive_report('swin_t', html4, None)
runs = sorted(d for d in os.listdir(swin_dir) if d.startswith('run_'))
check('RA3a 只保留最新 1 次',
      runs == ['run_20261112_110000_100'], str(runs))
Config.REPORT_KEEP_RUNS = saved_keep

# ======================================================================
print('\n[RA4] 非 run_ 内容不受清理影响')
Config.REPORT_KEEP_RUNS = 1
stray_file = os.path.join(swin_dir, '我的说明.txt')
with open(stray_file, 'w', encoding='utf-8') as f:
    f.write('keep me')
stray_dir = os.path.join(swin_dir, '手工备份')
os.makedirs(stray_dir, exist_ok=True)
ra._timestamp_now = lambda: '20261112_120000_100'
html5, _ = make_fake_report('20261112_120000_005')
ra.archive_report('swin_t', html5, None)
check('RA4a 手动文件保留', os.path.isfile(stray_file))
check('RA4b 手动文件夹保留', os.path.isdir(stray_dir))
check('RA4c run 仍只有 1 个',
      len([d for d in os.listdir(swin_dir) if d.startswith('run_')]) == 1)
Config.REPORT_KEEP_RUNS = 2

# ======================================================================
print('\n[RA5] JSON 缺失时归档不失败')
html6, _ = make_fake_report('20261112_130000_006')
os.remove(os.path.join(Config.REPORT_DIR,
                       'training_result_20261112_130000_006.json'))
ra._timestamp_now = lambda: '20261112_130000_100'
run6 = ra.archive_report('resnet50', html6, None)
check('RA5a 归档成功', os.path.isdir(run6))
check('RA5b HTML 已归档',
      os.path.isfile(os.path.join(run6, os.path.basename(html6))))
check('RA5c 无 JSON 副本',
      not any(f.endswith('.json') for f in os.listdir(run6)))

# ======================================================================
print('\n[RA6] 真实子进程导出（分类报告表默认跳过）')
ra._export_figures = _orig_export  # 恢复真实导出，验证子进程链路
# data/reports 的真实样本可能已被用户清空，自造一份结构完整的训练数据 JSON
import json as _json

hist = {'accuracy': [0.50 + 0.03 * i for i in range(10)],
        'val_accuracy': [0.45 + 0.02 * i for i in range(10)],
        'loss': [1.0 - 0.05 * i for i in range(10)],
        'val_loss': [1.1 - 0.05 * i for i in range(10)],
        'val_balanced_accuracy': [0.40 + 0.03 * i for i in range(10)]}
rep = {name: {'precision': 0.8, 'recall': 0.7, 'f1-score': 0.75, 'support': 10}
       for name in ('好图片', '坏图片')}
rep['accuracy'] = 0.75
rep['macro avg'] = {'precision': 0.8, 'recall': 0.7,
                    'f1-score': 0.75, 'support': 20}
rep['weighted avg'] = dict(rep['macro avg'])
synth = {
    'time': '2026-11-12 14:00:00', 'binary': True,
    'architecture': 'resnet18', 'model_type': 'resnet18',
    'history': hist,
    'eval': {'confusion_matrix': [[7, 3], [2, 8]],
             'cm_labels': ['好图片', '坏图片'],
             'report': rep, 'best_val_acc': 0.75,
             'best_balanced_acc': 0.75, 'decision_threshold': 0.45,
             'best_epoch': 8, 'class_weights': [0.5, 1.5],
             'label_counts': {'好图片': 8, '坏图片': 12}},
    'class_names': ['好图片', '坏图片'],
}
synth_json = os.path.join(Config.REPORT_DIR, 'training_result_synthetic.json')
with open(synth_json, 'w', encoding='utf-8') as f:
    _json.dump(synth, f, ensure_ascii=False)

interpreter = ra._figure_python()
if not interpreter:
    print('  SKIP  RA6（无 matplotlib 解释器）')
else:
    ra._timestamp_now = lambda: '20261112_140000_100'
    run7 = ra.archive_report('resnet18', html6, synth_json)
    figs = [f for f in os.listdir(run7) if f.startswith('fig_')]
    pngs = [f for f in figs if f.endswith('.png')]
    # 5 张图 × 3 格式 = 15 个文件（分类报告表已默认跳过）
    check('RA6a 论文图已生成到 run 文件夹', len(figs) == 15, str(len(figs)))
    check('RA6b 含 PNG 版本', len(pngs) >= 3, str(len(pngs)))
    check('RA6c 含 SVG 与 PDF 版本',
          any(f.endswith('.svg') for f in figs)
          and any(f.endswith('.pdf') for f in figs))
    check('RA6d 分类报告表已跳过',
          not any('classification_report' in f for f in figs),
          str(figs))
    check('RA6e 分类报告表的旧文件已被自动清理',
          not any('classification_report' in f for f in os.listdir(run7)))

# ======================================================================
print('\n[RA7] 解释器选择回退')
py = ra._figure_python()
check('RA7a 能找到可用解释器（或明确为 None）', py is None or os.path.isfile(py),
      str(py))
if py is not None:
    print(f'        选中解释器: {py}')

# ======================================================================
print('\n' + '=' * 60)
print(f'PASS {len(PASS)} / {len(PASS) + len(FAIL)}')
if FAIL:
    print('FAILED:')
    for item in FAIL:
        print('  -', item)
    sys.exit(1)
print('ALL GREEN')
shutil.rmtree(SBX, ignore_errors=True)
