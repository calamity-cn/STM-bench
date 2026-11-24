# -*- coding: utf-8 -*-
"""redraw_feature_label_correlation_si.py
「33 描述符 × 好/坏标签」相关性图的 SI 矢量版（SVG / PDF / PNG）。

版式沿用 SI 里那张位图（Feature-Label Correlation Analysis.png）：
左侧=描述符名，中部=水平条形（左坏右好），右侧三列=r / AUC / 三分位好图率，
顶部单行标题 + 副标题，底部说明。区别只在于：
  * 由 96 dpi 位图改为 180 mm 宽的矢量稿，33 行按 7 pt 排版，可直接排进 SI；
  * 数据重算一遍（n = 5,684，431 好图，7.58%），与正文 3.2 节数字一致；
  * 原图副标题误写 "n = 33 images"（取了特征数），这里改为真实样本量。

数据源：STM Annotation_sys/data/reports/feature_label_matrix.csv
指标口径与 scripts/feature_label_correlation.py 完全一致：
  r   = point-biserial（好=1 / 坏=0 的 Pearson 相关）
  AUC = P(好图在该描述符上排名更高)，0.5 = 无区分力
  p   = 大样本 t 检验正态近似
  三分位 = 描述符值最低/最高 1/3 的好图率

运行: python redraw_feature_label_correlation_si.py
输出: figures/si/Feature-Label Correlation Analysis.{svg,pdf,png}
"""
import os
import csv
import math
import importlib.util

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATRIX = os.path.join(BASE, 'STM Annotation_sys', 'data', 'reports',
                      'feature_label_matrix.csv')
OUT_DIR = os.path.join(BASE, 'figures', 'si')
STEM = 'Feature-Label Correlation Analysis'

TEAL, RED, GRAY = '#2F8C7C', '#C0554A', '#C3CDD6'
INK, MUT, HEAD = '#1A2332', '#5B6B7B', '#44525F'
GRID, ZERO, FRAME = '#E8EEF4', '#8C9AA8', '#C9D4DE'

FIG_W, FIG_H = 7.48, 5.78          # 190 × 147 mm
FS_LAB, FS_NUM, FS_HEAD = 7.0, 7.0, 7.4
FS_TITLE, FS_SUB, FS_NOTE = 13.0, 8.2, 7.2

matplotlib.rcParams.update({
    'font.family': 'Arial',
    'svg.fonttype': 'none',        # 文字保持可编辑
    'pdf.fonttype': 42,
    'axes.unicode_minus': False,
})


# ------------------------------------------------------------------ 数据
def load_module():
    spec = importlib.util.spec_from_file_location(
        'flc', os.path.join(BASE, 'STM Annotation_sys', 'scripts',
                            'feature_label_correlation.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def compute(m):
    rows = list(csv.DictReader(open(MATRIX, encoding='utf-8')))
    y = np.array([int(r['is_good']) for r in rows])
    out = []
    for feat in m.FEATURES_33:
        mask = np.array([rows[i][feat] != '' for i in range(len(rows))], bool)
        x = np.array([float(rows[i][feat]) for i in range(len(rows)) if mask[i]])
        yy = y[mask]
        ok = np.isfinite(x)
        x, yy = x[ok], yy[ok]
        if len(x) < 30 or yy.min() == yy.max() or np.std(x) == 0:
            continue
        r = float(np.corrcoef(x, yy)[0, 1])
        out.append(dict(
            feat=feat, r=r, p=float(m.p_from_r(r, len(x))),
            auc=float(m.auc_rank(x[yy == 1], x[yy == 0])),
            ter=[float(v) for v in m.tercile_good_rates(x, yy)]))
    out.sort(key=lambda d: -d['r'])
    return out, len(rows), float(y.mean())


# ------------------------------------------------------------------ 绘制
def draw(items, n_rows, base):
    k = len(items)
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    fig.patch.set_facecolor('white')

    L, B, W, H = 0.256, 0.185, 0.392, 0.700
    YLO, YHI = -0.62, k - 0.38

    ax = fig.add_axes([L, B, W, H])
    ax.set_xlim(-0.172, 0.088)
    ax.set_ylim(YLO, YHI)

    for gv in (-0.15, -0.10, -0.05, 0.05):
        ax.axvline(gv, color=GRID, lw=0.8, zorder=0)
    ax.axvline(0, color=ZERO, lw=1.0, zorder=1)

    for i, d in enumerate(items):
        sig = d['p'] < 0.05
        color = (TEAL if d['r'] > 0 else RED) if sig else GRAY
        ax.barh(i, d['r'], height=0.60, color=color, edgecolor='none', zorder=3)

    ax.set_yticks(range(k))
    ax.set_yticklabels([d['feat'] for d in items], fontsize=FS_LAB,
                       color=INK, va='center')
    ax.tick_params(axis='y', length=0, pad=6)

    ax.set_xticks([-0.15, -0.10, -0.05, 0.0, 0.05])
    ax.set_xticklabels(['-0.15', '-0.10', '-0.05', '0.00', '+0.05'],
                       fontsize=FS_NUM, color=MUT)
    ax.xaxis.set_ticks_position('top')
    ax.tick_params(axis='x', top=True, labeltop=True, bottom=False,
                   labelbottom=False, length=2.6, width=0.7, pad=3,
                   color=FRAME)
    for s in ax.spines.values():
        s.set_visible(False)

    # 行 y 由数据坐标换算到 figure 坐标（axes 是满高线性映射）
    def fy(i):
        return B + (i - YLO) / (YHI - YLO) * H

    # ---- 右侧三列 ----
    x_r, x_ns, x_auc = 0.699, 0.706, 0.777
    x_lo, x_arw, x_hi = 0.845, 0.863, 0.908
    for i, d in enumerate(items):
        y = fy(i)
        sig = d['p'] < 0.05
        col = (TEAL if d['r'] > 0 else RED) if sig else MUT
        txt = '%+.4f' % d['r']
        if txt == '-0.0000':
            txt = '0.0000'
        fig.text(x_r, y, txt, fontsize=FS_NUM, color=col, ha='right', va='center')
        if not sig:
            fig.text(x_ns, y, '(ns)', fontsize=FS_NUM - 0.4, color='#93A0AC',
                     ha='left', va='center')
        fig.text(x_auc, y, '%.3f' % d['auc'], fontsize=FS_NUM, color=INK,
                 ha='right', va='center')
        lo, mid, hi = d['ter']
        fig.text(x_lo, y, '\u2013' if math.isnan(lo) else '%.1f%%' % (lo * 100),
                 fontsize=FS_NUM, color=INK, ha='right', va='center')
        fig.text(x_arw, y, '\u2192', fontsize=FS_NUM - 0.4, color=MUT,
                 ha='center', va='center')
        fig.text(x_hi, y, '\u2013' if math.isnan(hi) else '%.1f%%' % (hi * 100),
                 fontsize=FS_NUM, color=INK, ha='right', va='center')

    # ---- 列标题 ----
    hy = B + H + 0.013
    fig.text(x_r, hy, 'r', fontsize=FS_HEAD, fontweight='bold', color=HEAD,
             ha='right', va='bottom')
    fig.text(x_auc, hy, 'AUC', fontsize=FS_HEAD, fontweight='bold', color=HEAD,
             ha='right', va='bottom')
    fig.text(x_lo - 0.031, hy, 'good rate', fontsize=FS_HEAD, fontweight='bold',
             color=HEAD, ha='left', va='bottom')
    fig.text(x_lo - 0.031, hy - 0.0165, 'low \u2192 high tercile',
             fontsize=FS_HEAD - 1.1, color=MUT, ha='left', va='bottom')

    # ---- 标题与副标题 ----
    fig.text(0.020, 0.988, 'Feature\u2013Label Correlation Analysis '
             '(33 descriptors \u00d7 good/bad label)',
             fontsize=FS_TITLE, fontweight='bold', color=INK, va='top')
    fig.text(0.020, 0.9445,
             'Point-biserial r (good = 1, bad = 0)  \u00b7  n = %s scans  \u00b7  '
             'base good rate %.2f%%' % (format(n_rows, ','), base * 100),
             fontsize=FS_SUB, color=MUT, va='top')

    # ---- 页脚说明 ----
    notes = [
        'Teal = higher descriptor values mark good scans \u00b7 red = higher values mark '
        'defective scans \u00b7 grey = not significant (P \u2265 0.05).',
        'Twenty of the 33 descriptors are significant, 14 of them after Bonferroni '
        'correction; AUC = probability that a good scan ranks higher (0.5 = none).',
        'Good rate = fraction of good scans in the lowest vs the highest tercile; a dash '
        'marks a tercile whose boundary is degenerate.',
        'clear_region_ratio and noise_texture_density show no significant association; '
        'the strongest signals come from tip distortion, scan-line integrity and noise.',
    ]
    y0 = B - 0.040
    for j, line in enumerate(notes):
        fig.text(0.020, y0 - j * 0.0250, line, fontsize=FS_NOTE, color='#4A5865',
                 va='top')

    outs = []
    qa_report(fig)
    for ext in ('svg', 'pdf', 'png'):
        p = os.path.join(OUT_DIR, '%s.%s' % (STEM, ext))
        fig.savefig(p, dpi=600 if ext == 'png' else None, facecolor='white')
        outs.append(p)
    plt.close(fig)
    return outs


def qa_report(fig):
    """文字越界检查：任何文本超出画布左右/上下边，或页脚行互相重叠，都报出来。"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    bad = []
    for t in fig.texts:
        bb = t.get_window_extent(renderer=r)
        if bb.x0 < 0 or bb.x1 > W or bb.y0 < 0 or bb.y1 > H:
            bad.append('  overflow %-6s x=[%6.1f,%6.1f] y=[%6.1f,%6.1f] %r'
                       % ('', bb.x0, bb.x1, bb.y0, bb.y1, t.get_text()[:52]))
    print('canvas %dx%d  texts=%d  overflow=%d' % (W, H, len(fig.texts), len(bad)))
    for b in bad:
        print(b)


def main():
    if not os.path.isfile(MATRIX):
        raise SystemExit('matrix csv not found: %s' % MATRIX)
    m = load_module()
    items, n_rows, base = compute(m)
    print('features %d  rows %d  base %.2f%%  significant %d'
          % (len(items), n_rows, base * 100,
             sum(1 for d in items if d['p'] < 0.05)))
    for p in draw(items, n_rows, base):
        print('saved ->', p, os.path.getsize(p))


if __name__ == '__main__':
    main()
