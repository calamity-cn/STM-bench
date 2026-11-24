# -*- coding: utf-8 -*-
"""
redraw_feature_label_correlation.py
「33 维特征 × 好图标签」相关性图 —— 竖排条形 + 柱顶数值 + 下方 Figure 注释。

版式（2026-11-06 重做）：仿论文单图风格，只保留条形与数值；r/AUC/五分位
三列与两组脚注全部收进下方注释。旧版另存 figures/feature_label_correlation_v1.png。

数据源：STM Annotation_sys/data/reports/feature_label_matrix.csv
（5,612 行 × 33 特征缓存，由 scripts/feature_label_correlation.py --reextract 生成；
 标注更新后先重跑那个脚本刷新缓存，再运行本脚本重画。）

指标（与 scripts/feature_label_correlation.py 完全同口径）：
  r_pb   = point-biserial（好图=1 / 坏图=0 的 Pearson 相关）
  AUC    = P(好图在该特征上排名更高)，0.5 = 无区分力（秩和法手算）
  p      = 大样本 t 检验的正态近似
  三分位 = 特征值最低/最高 1/3 图片的好图率

运行: python redraw_feature_label_correlation.py
输出: figures/feature_label_correlation.png（横版，覆盖）
"""
import os
import csv
import math

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATRIX_CSV = os.path.join(BASE, 'STM Annotation_sys', 'data', 'reports',
                          'feature_label_matrix.csv')
OUT = os.path.join(BASE, 'figures', 'feature_label_correlation.png')

TEAL, RED, GRAY = '#2F8C7C', '#C0554A', '#C3CDD6'
INK, MUT = '#1A2332', '#5B6B7B'


def auc_rank(g, b):
    """Mann-Whitney AUC（并列取平均秩）。g/b: 好图/坏图在该特征上的取值。"""
    import numpy as np
    x = np.concatenate([g, b])
    order = np.argsort(x, kind='mergesort')
    xs = x[order]
    ranks = np.empty(len(x), float)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n1, n0 = len(g), len(b)
    return (ranks[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def p_from_r(r, n):
    """大样本双侧 p（正态近似 t）。"""
    if n <= 2 or abs(r) >= 1:
        return math.nan
    t = r * math.sqrt((n - 2) / (1 - r * r))
    return math.erfc(abs(t) / math.sqrt(2))


def quintile_good_rates(x, y):
    """五分位：按特征值把样本等分 5 桶（各 20%），返回每桶好图率（低→高）。"""
    import numpy as np
    qs = np.percentile(x, [20, 40, 60, 80])
    idx = np.searchsorted(qs, x, side='right')   # 0..4
    rates = []
    for k in range(5):
        m = idx == k
        rates.append(y[m].mean() if m.any() else math.nan)
    return rates


def load_results():
    import numpy as np
    rows = list(csv.DictReader(open(MATRIX_CSV, encoding='utf-8')))
    feats = [k for k in rows[0] if k not in ('image', 'year', 'is_good')]
    y_all = np.array([int(r['is_good']) for r in rows])
    out = []
    for feat in feats:
        vals, yy = [], []
        for i, r in enumerate(rows):
            if r[feat] != '':
                vals.append(float(r[feat]))
                yy.append(y_all[i])
        x = np.array(vals)
        yy = np.array(yy)
        ok = np.isfinite(x)
        x, yy = x[ok], yy[ok]
        if len(x) < 30 or yy.min() == yy.max() or np.std(x) == 0:
            continue
        r = float(np.corrcoef(x, yy)[0, 1])
        g, b = x[yy == 1], x[yy == 0]
        auc = auc_rank(g, b)
        p = p_from_r(r, len(x))
        q5 = quintile_good_rates(x, yy)
        out.append({'feat': feat, 'n': len(x), 'r': r, 'p': p, 'auc': auc,
                    'q5': q5})
    out.sort(key=lambda d: -d['r'])
    return out, y_all.mean(), len(rows)


def draw(items, base_rate, n_ann):
    """竖排条形图 + 柱顶数值 + 斜排类别名 + 下方 Figure 注释（仿论文版式）。

    旧版把 r / AUC / 五分位好图率做成右侧三列，信息重复且挤占画面；
    新版只留"条形 + 数值"，其余统计量收进下方一段注释。
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n = len(items)
    FIG_W, FIG_H = 11.69, 9.90                       # A4 横向宽度
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    fig.patch.set_facecolor('white')

    ax = fig.add_axes([0.100, 0.490, 0.878, 0.470])
    ax.set_facecolor('white')
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-0.186, 0.108)

    # 水平网格（只画刻度线，不画边框）——对应参考图的浅色横线
    for gv in (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10):
        ax.axhline(gv, color='#E8EEF4', linewidth=0.8, zorder=0)
    ax.axhline(0.0, color='#9AA7B2', linewidth=1.2, zorder=1)
    ax.set_yticks([-0.15, -0.10, -0.05, 0.0, 0.05, 0.10])
    ax.set_yticklabels(['-0.15', '-0.10', '-0.05', '0.00', '0.05', '0.10'],
                       fontsize=11.5, color=MUT)
    ax.set_ylabel('Point-biserial r', fontsize=12.5, color=MUT, labelpad=8)
    ax.tick_params(axis='y', length=0, pad=3)

    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#C9D4DE')
        ax.spines[side].set_linewidth(0.8)

    # 柱顶数值：6pt、两位小数，正负分别放在柱尖外侧
    for i, d in enumerate(items):
        ns = d['p'] >= 0.05
        color = GRAY if ns else (TEAL if d['r'] > 0 else RED)
        ax.bar(i, d['r'], width=0.62, color=color, edgecolor='none', zorder=3)
        up = d['r'] >= 0
        # 两位小数，正数不带 "+"：柱间距只有 23pt，带正号会顶到相邻数值
        txt = f'{d["r"]:.2f}' if abs(d['r']) >= 0.005 else '0.00'
        ax.text(i, d['r'] + (0.005 if up else -0.005), txt,
                ha='center', va='bottom' if up else 'top', fontsize=7.8,
                color=(MUT if ns else color), zorder=4)

    ax.set_xticks(range(n))
    ax.set_xticklabels([d['feat'] for d in items], rotation=50, ha='right',
                       rotation_mode='anchor', fontsize=11.0,
                       family='Consolas', color=INK)
    ax.tick_params(axis='x', length=0, pad=2)

    # ---- 下方 Figure 注释：把被删掉的 AUC / 五分位 / 显著性说明收进来 ----
    fig_no = 'Figure 3'          # ← 按论文里的实际图号改这一处即可
    lead = f'{fig_no} | Feature–label correlation across 33 structural features.'
    body = [
        'Point-biserial r between each feature and the good/bad label (good = 1, bad = 0; n = 5,612 scans, 7.59% good). Bars are ranked',
        'by r; teal = higher values favour good images, red = higher values favour bad images, gray = not significant (p \u2265 0.05; 20 of 33',
        'features significant). AUCs span 0.27\u20130.58 (0.50 = no discrimination), consistent with the shift in good-image rate from the',
        'lowest to the highest quintile of feature values (row_color_continuity 3.0% \u2192 9.2%; tip_stretched_region_ratio 11.9% \u2192 0.7%).',
        'Strongest signals come from tip distortion and scan noise; clear/blur_region_ratio and noise_texture_density show no link.',
    ]
    fig.text(0.078, 0.232, lead, fontsize=13.5, fontweight='bold', color=INK)
    for k, line in enumerate(body):
        fig.text(0.078, 0.188 - k * 0.0255, line, fontsize=10.8, color='#3C4A57')

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=300, facecolor='white')
    plt.close(fig)


def main():
    if not os.path.isfile(MATRIX_CSV):
        raise SystemExit(f'matrix csv not found: {MATRIX_CSV}\n'
                         'run scripts/feature_label_correlation.py --reextract first')
    items, base_rate, n_ann = load_results()
    print(f'features: {len(items)}  annotations: {n_ann}  base good rate: {base_rate * 100:.2f}%')
    for d in items[:8]:
        print(f'  {d["feat"]:<34} r={d["r"]:+.4f}  AUC={d["auc"]:.4f}')
    draw(items, base_rate, n_ann)
    print('saved ->', OUT)


if __name__ == '__main__':
    main()
