# -*- coding: utf-8 -*-
"""把训练报告导出为论文可用的图片：每部分一张图，PNG + SVG + PDF 三件套。

字号按论文规格放大（标签 24pt / 刻度 20pt / 图例 20pt，约为界面报告的 3 倍），
无大标题（caption 写进论文正文），SVG 文字转路径（svg.fonttype='path'），
与 figures/ 下其他论文图风格一致。

数据源（二选一，默认自动找最新）：
  --json PATH   training_result_<ts>.json（训练时自动落盘的精确结构化数据）
  --html PATH   training_report_<ts>.html（旧报告，从 HTML/SVG 解析，曲线值有
                ~0.01 的量化误差）
  都不给 → 依次找 REPORT_DIR 下最新 training_result_*.json，否则最新 HTML。

输出：--out 目录（默认 data/reports/paper_figures/），文件名：
  fig_class_distribution / fig_loss_curves / fig_accuracy_curves /
  fig_confusion_matrix / fig_classification_report（二元模式加 _binary 后缀）

运行环境：python（3.13，有 matplotlib）。
示例：
  python scripts/export_training_report_figures.py
"""
import argparse
import glob
import json
import os
import re
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from config import Config

# ----------------------------------------------------------------------
# 论文图样式：中文字体 + 大字号
# ----------------------------------------------------------------------
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['svg.fonttype'] = 'path'
plt.rcParams['pdf.fonttype'] = 42

FS_LABEL = 24      # 轴标题
FS_TICK = 20       # 刻度
FS_LEGEND = 20     # 图例
FS_ANNO = 18       # 数字标注
FS_TABLE = 19      # 表格文字

C_TRAIN = '#1976D2'
C_VAL = '#F57C00'
C_GOOD = '#2E7D32'

FORMATS = ('png', 'svg', 'pdf')

#: 类别名 → 论文用英文（图上**严禁出现中文**，未收录的类别回退为 Class N）
LABEL_EN = {
    '好图片': 'Good image',
    '坏图片': 'Bad image',
    '不确定': 'Uncertain',
    '无用图像': 'Useless image',
    '未分类': 'Unclassified',
    '仪器故障': 'Instrument failure',
    '噪音过大': 'Excessive noise',
    '针尖问题': 'Tip problem',
    '探针损坏': 'Damaged tip',
    '漂移': 'Drift',
    '图像模糊': 'Blurry image',
    '不稳定': 'Unstable',
    '其他问题': 'Other issue',
    '样品污染': 'Sample contamination',
    '未注明原因': 'Unspecified',
    'macro avg': 'Macro avg',
    'weighted avg': 'Weighted avg',
    'accuracy': 'Accuracy',
}

_CJK = re.compile(r'[\u4e00-\u9fff]')


def en_label(name, index=0):
    """类别名英文化；未收录的中文回退为 Class N（保证图上零中文）。"""
    mapped = LABEL_EN.get(name)
    if mapped:
        return mapped
    if _CJK.search(name):
        print(f'  [警告] 类别 "{name}" 未收录英文名，图中改用 Class {index + 1}')
        return f'Class {index + 1}'
    return name


def save_all(fig, out_dir, name):
    """保存三件套，并强制校验图上无中文字符（论文图只允许英文）。"""
    from matplotlib.text import Text
    chinese = [text.get_text() for text in fig.findobj(Text)
               if text.get_text() and _CJK.search(text.get_text())]
    if chinese:
        raise ValueError(f'图 {name} 含中文文本（论文图要求全英文）: {chinese}')

    paths = []
    for ext in FORMATS:
        path = os.path.join(out_dir, f'{name}.{ext}')
        fig.savefig(path, dpi=600, bbox_inches='tight',
                    facecolor='white')
        paths.append(path)
    plt.close(fig)
    return paths


# ----------------------------------------------------------------------
# 数据加载
# ----------------------------------------------------------------------

def load_data(args):
    if args.json:
        with open(args.json, encoding='utf-8') as handle:
            return json.load(handle)
    if args.html:
        return parse_html_report(args.html)
    report_dir = Config.REPORT_DIR
    jsons = sorted(glob.glob(os.path.join(report_dir, 'training_result_*.json')))
    jsons = [j for j in jsons if 'latest' not in os.path.basename(j)]
    if jsons:
        with open(jsons[-1], encoding='utf-8') as handle:
            return json.load(handle)
    htmls = [h for h in sorted(glob.glob(os.path.join(report_dir, 'training_report_*.html')))
             if 'latest' not in os.path.basename(h)]
    if htmls:
        return parse_html_report(htmls[-1])
    raise SystemExit(f'未找到训练结果数据（{report_dir} 下无 json/html），'
                     f'可用 --json 或 --html 指定。')


# ----------------------------------------------------------------------
# HTML 解析（旧报告回退路径）
# ----------------------------------------------------------------------

def _polyline_to_values(points, y_max, y_min, height=240, mt=14, mb=30):
    ys = [float(p.split(',')[1]) for p in points.strip().split(' ')]
    plot_h = height - mt - mb
    return [y_max - (y_max - y_min) * (y - mt) / plot_h for y in ys]


def parse_curves(html):
    """从两个 SVG 块解析 (loss 曲线, acc 曲线)，各含 train/val 序列。"""
    blocks = re.findall(r'<svg viewBox="0 0 860 240".*?</svg>', html, re.S)
    curves = []
    for block in blocks:
        tick_texts = re.findall(
            r'<text x="\d+" y="[\d.]+" text-anchor="end"[^>]*>([\d.]+)</text>', block)
        ticks = [float(t) for t in tick_texts[:5]]
        y_max, y_min = ticks[0], ticks[-1]
        series = {}
        for color, key in (('#F57C00', 'val'), ('#1976D2', 'train')):
            match = re.search(
                r'<polyline points="([^"]+)" fill="none" stroke="%s"' % color,
                block)
            if match:
                series[key] = _polyline_to_values(match.group(1), y_max, y_min)
        curves.append(series)
    return curves[0], curves[1]


def parse_html_report(path):
    with open(path, encoding='utf-8') as handle:
        html = handle.read()
    data = {'source': os.path.basename(path), 'eval': {}}
    ev = data['eval']

    match = re.search(r'<div class="sub">生成时间 ([^　]+)', html)
    data['time'] = match.group(1) if match else ''
    data['binary'] = '二元分类（好图 / 坏图）' in html
    match = re.search(r'生成时间 .*?·\s*([^　·]+?)　·　', html)
    data['architecture'] = match.group(1).strip() if match else '未知'

    for key, label in (('n_samples', '训练样本'),
                       ('n_train', '训练集 / 验证集'),
                       ('best_val_acc', '最佳验证准确率'),
                       ('best_epoch', '最佳 epoch'),
                       ('input_size', '输入尺寸'),
                       ('device', '设备')):
        match = re.search(r'<div class="k">%s</div><div class="v[^"]*">([^<]+)</div>'
                          % re.escape(label), html)
        if match:
            ev[key] = match.group(1)

    ev['label_counts'] = {
        name: int(count) for name, count in re.findall(
            r'<div class="bar-name">([^<]+)</div>.*?'
            r'<div class="bar-count">(\d+) 张', html, re.S)
    }

    if '<svg' in html:
        loss, acc = parse_curves(html)
        data['history'] = {
            'loss': loss.get('train', []), 'val_loss': loss.get('val', []),
            'accuracy': acc.get('train', []), 'val_accuracy': acc.get('val', []),
        }

    report = {}
    for match in re.finditer(
            r'<tr( class="avg")?><td style="text-align:left">([^<]+)</td>'
            r'<td>([\d.]+)</td><td>([\d.]+)</td><td>([\d.]+)</td><td>(\d+)</td></tr>',
            html):
        name = match.group(2)
        report[name] = {'precision': float(match.group(3)),
                        'recall': float(match.group(4)),
                        'f1-score': float(match.group(5)),
                        'support': int(match.group(6))}
    match = re.search(
        r'<td style="text-align:left">accuracy</td><td colspan="2">([\d.]+)%</td>',
        html)
    if match:
        report['accuracy'] = float(match.group(1)) / 100
    ev['report'] = report

    cm_labels = re.findall(r'<th>真实 \\ 预测</th>(.*?)</tr>', html, re.S)
    if cm_labels:
        ev['cm_labels'] = re.findall(r'<th>([^<]+)</th>', cm_labels[0])
        matrix, row_totals = [], []
        for match in re.finditer(
                r'<td class="rown">([^（<]+)（真实 (\d+)）</td>(.*?)</tr>', html, re.S):
            row_totals.append(int(match.group(2)))
            cells = re.findall(
                r'<td class="(?:diag|off)">(\d+)(?:<br><span[^>]*>\d+%</span>)?</td>',
                match.group(3))
            matrix.append([int(c) for c in cells])
        ev['confusion_matrix'] = matrix

    match = re.search(r'早停[^<]*实际训练\s*(\d+)', html)
    if match:
        ev['epochs_run'] = int(match.group(1))
        ev['early_stopped'] = True
    return data


# ----------------------------------------------------------------------
# 论文图：每部分一张
# ----------------------------------------------------------------------

def fig_class_distribution(data, out_dir, suffix):
    counts = (data.get('eval') or {}).get('label_counts')
    if not counts:
        print('  跳过 fig_class_distribution（无类别分布数据）')
        return []
    items = sorted(counts.items(), key=lambda kv: kv[1])
    names = [en_label(name, index) for index, (name, _) in enumerate(items)]
    values = [v for _, v in items]
    total = sum(values)

    fig, ax = plt.subplots(figsize=(8, max(3.2, 0.85 * len(names) + 1.2)))
    bars = ax.barh(names, values, color='#42A5F5', edgecolor='#1565C0', height=0.62)
    for bar, value in zip(bars, values):
        ax.text(bar.get_width() + total * 0.012, bar.get_y() + bar.get_height() / 2,
                f'{value} ({100.0 * value / total:.1f}%)',
                va='center', fontsize=FS_ANNO, color='#37474F')
    ax.set_xlabel('Number of images', fontsize=FS_LABEL)
    ax.set_xlim(0, max(values) * 1.22)
    ax.tick_params(axis='x', labelsize=FS_TICK)
    ax.tick_params(axis='y', labelsize=FS_TICK)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='x', color='#ECEFF1', linewidth=1)
    ax.set_axisbelow(True)
    return save_all(fig, out_dir, f'fig_class_distribution{suffix}')


def _curve_fig(series, y_label, y_max=None):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for name, color, values in series:
        if values:
            ax.plot(range(1, len(values) + 1), values, color=color,
                    linewidth=2.8, label=name)
    if y_max:
        ax.set_ylim(0, y_max)
    ax.set_xlabel('Epoch', fontsize=FS_LABEL)
    ax.set_ylabel(y_label, fontsize=FS_LABEL)
    ax.tick_params(labelsize=FS_TICK)
    ax.legend(fontsize=FS_LEGEND, frameon=False, loc='best')
    ax.grid(color='#ECEFF1', linewidth=1)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    return fig


def fig_curves(data, out_dir, suffix):
    hist = data.get('history')
    if not hist or not hist.get('accuracy'):
        print('  跳过曲线图（无训练历史）')
        return []
    paths = []
    fig = _curve_fig([('Training loss', C_TRAIN, hist.get('loss')),
                      ('Validation loss', C_VAL, hist.get('val_loss'))], 'Loss')
    paths += save_all(fig, out_dir, f'fig_loss_curves{suffix}')
    fig = _curve_fig([('Training accuracy', C_TRAIN, hist.get('accuracy')),
                      ('Validation accuracy', C_VAL, hist.get('val_accuracy'))],
                     'Accuracy', y_max=1.0)
    paths += save_all(fig, out_dir, f'fig_accuracy_curves{suffix}')
    # 平衡准确率（仅验证集有记录）：类别不平衡时论文里更该报这个
    balanced = hist.get('val_balanced_accuracy')
    if balanced:
        fig = _curve_fig([('Validation balanced accuracy', C_GOOD, balanced)],
                         'Balanced accuracy', y_max=1.0)
        paths += save_all(fig, out_dir, f'fig_balanced_accuracy_curves{suffix}')
    return paths


def fig_confusion_matrix(data, out_dir, suffix):
    ev = data.get('eval') or {}
    matrix, labels = ev.get('confusion_matrix'), ev.get('cm_labels')
    if not matrix or not labels:
        print('  跳过 fig_confusion_matrix（无混淆矩阵数据）')
        return []
    cm = np.array(matrix, dtype=float)
    n = len(labels)
    en_labels = [en_label(name, index) for index, name in enumerate(labels)]
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    im = ax.imshow(cm, cmap='Blues', vmin=0)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    for r in range(n):
        for c in range(n):
            value = int(cm[r, c])
            color = 'white' if cm[r, c] > cm.max() * 0.55 else '#263238'
            weight = 'bold' if c == r else 'normal'
            ax.text(c, r - 0.12, str(value), ha='center', va='center',
                    fontsize=FS_ANNO, color=color, fontweight=weight)
            pct = 100.0 * cm[r, c] / row_sums[r, 0]
            ax.text(c, r + 0.22, f'{pct:.0f}%', ha='center', va='center',
                    fontsize=FS_ANNO - 5, color=color)
    ax.set_xticks(range(n), en_labels, fontsize=FS_TICK, rotation=30, ha='right')
    ax.set_yticks(range(n), en_labels, fontsize=FS_TICK)
    ax.set_xlabel('Predicted label', fontsize=FS_LABEL)
    ax.set_ylabel('True label', fontsize=FS_LABEL)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.ax.tick_params(labelsize=FS_TICK)
    ax.set_axisbelow(True)
    return save_all(fig, out_dir, f'fig_confusion_matrix{suffix}')


def fig_classification_report(data, out_dir, suffix):
    report = (data.get('eval') or {}).get('report')
    if not report:
        print('  跳过 fig_classification_report（无分类报告数据）')
        return []
    rows = [(name, row) for name, row in report.items() if name != 'accuracy']
    # 4 列与 cell_text 一一对应；类别名走 rowLabels（表格左侧），不占数据列
    headers = ['Precision', 'Recall', 'F1', 'Support']
    cell_text, row_labels = [], []
    for index, (name, row) in enumerate(rows):
        row_labels.append(en_label(name, index))
        cell_text.append([
            f'{row["precision"]:.2f}', f'{row["recall"]:.2f}',
            f'{row["f1-score"]:.2f}', str(int(row['support']))])
    if 'accuracy' in report:
        support = int(report.get('macro avg', {}).get('support', 0))
        row_labels.append('Accuracy')
        cell_text.append([f'{report["accuracy"]:.2%}', '', '', str(support)])

    fig, ax = plt.subplots(figsize=(7.5, 0.52 * len(rows) + 1.6))
    ax.axis('off')
    table = ax.table(cellText=cell_text, rowLabels=row_labels,
                     colLabels=headers, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(FS_TABLE)
    table.scale(1, 1.7)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('#CFD8DC')
        if r == 0 or c == -1:
            cell.set_facecolor('#ECEFF1')
            cell.set_text_props(fontweight='bold')
        elif row_labels[r - 1] in ('Macro avg', 'Weighted avg', 'Accuracy'):
            cell.set_facecolor('#F5F7FA')
    return save_all(fig, out_dir, f'fig_classification_report{suffix}')


# ----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='训练报告 → 论文图（png+svg+pdf）')
    parser.add_argument('--json', help='training_result_<ts>.json 路径')
    parser.add_argument('--html', help='training_report_<ts>.html 路径（回退解析）')
    parser.add_argument('--out', default=None, help='输出目录')
    parser.add_argument('--report-table', action='store_true',
                        help='额外生成分类报告表图（默认跳过：数据在 '
                             'HTML 报告与 JSON 里都有，论文中直接排表格即可）')
    args = parser.parse_args()

    data = load_data(args)
    out_dir = args.out or os.path.join(Config.REPORT_DIR, 'paper_figures')
    os.makedirs(out_dir, exist_ok=True)
    suffix = '_binary' if data.get('binary') else ''

    ev = data.get('eval') or {}
    print(f"数据源: {data.get('source') or data.get('time') or 'json'}"
          f"（{data.get('architecture')}，{'二元' if data.get('binary') else '多分类'}）")
    outputs = {}
    outputs['类别分布'] = fig_class_distribution(data, out_dir, suffix)
    outputs['曲线图'] = fig_curves(data, out_dir, suffix)
    outputs['混淆矩阵'] = fig_confusion_matrix(data, out_dir, suffix)
    if args.report_table:
        outputs['分类报告表'] = fig_classification_report(data, out_dir, suffix)
    else:
        # 跳过生成；同时清理输出目录里已有的旧版文件，避免残留过期数据
        import glob as _glob
        removed = []
        for old_path in _glob.glob(os.path.join(
                out_dir, f'fig_classification_report{suffix}.*')):
            try:
                os.remove(old_path)
                removed.append(os.path.basename(old_path))
            except OSError:
                pass
        note = '已按默认跳过（--report-table 可生成）'
        if removed:
            note += '，并清理旧文件: ' + ', '.join(removed)
        print(f'分类报告表: {note}')

    print('-' * 50)
    total = 0
    for name, paths in outputs.items():
        for path in paths:
            size_kb = os.path.getsize(path) / 1024
            total += size_kb
            print(f'  {name}: {os.path.basename(path)}  ({size_kb:.0f} KB)')
    print(f'共 {sum(len(p) for p in outputs.values())} 个文件，'
          f'合计 {total / 1024:.1f} MB → {out_dir}')


if __name__ == '__main__':
    main()
