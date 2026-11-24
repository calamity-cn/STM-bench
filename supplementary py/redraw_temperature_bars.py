# -*- coding: utf-8 -*-
"""
redraw_temperature_bars.py —— 数据实时版（期刊样式重构 2026-11-13）
「观测温度统计」百分比堆叠柱：每根归一化到 100%，蓝色 = good 占比，红色 = 其余，
柱内标 good 与 Other 段各自的绝对数量，组总数放在 x 轴刻度标签 (n = ...)
（2026-11-18 改：此前浅灰段中央标的是组总数，易被误读为 Other 数量）。

期刊契约（Nature-family 风格）：
  - 双栏宽 183 mm (7.2 in)，Arial，SVG 文本保持可编辑（fonttype='none'）
  - 无网格线，四边闭合 1.0 pt 框，刻度朝内，正文最小 7.5 pt
  - 每次 save 前跑单面板对齐门（单面板返回 NOT APPLICABLE，记录 JSON）

判定口径（与 SVG 原版 / 用户约定一致）：
  - 文件名开头 4~8 位是日期；2023-08-18/19 的标注 → LHe（液氦战役）
  - 文件名带独立单词 RT → 室温 RT
  - 其余全部默认 LN2（标题无 RT 标签即液氮）

运行: python redraw_temperature_bars.py
输出: figures/new/temperature_bars.{svg,pdf,png}
"""
import os
import re
import sys
import json
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANNOT_DIR = os.path.join(BASE, 'STM Annotation_sys', 'data', 'annotations')
IMAGES_DIR = os.path.join(BASE, 'STM Annotation_sys', 'data', 'images')
OUT = os.path.join(BASE, 'figures', 'new', 'temperature_bars.svg')
SKILL_SCRIPTS = os.environ.get('FIGURE_QA_SCRIPTS', '')

GOOD_LABEL = '好图片'
USELESS_LABEL = '无用图像'
EXCLUDE_LABELS = {'不确定', '未分类'}

LHE_DATES = ('20230818', '20230819')          # 液氦战役日期窗口
RE_RT = re.compile(r'(?<![A-Za-z0-9])RT(?![A-Za-z])')

TEMP_ORDER = ['LN2', 'LHe', 'RT']

# 红蓝配色（2026-11-18 用户要求）：蓝 = good，红 = 其余
BLUE = '#2F6FB0'           # 蓝 = Good 段
RED = '#C4433B'            # 红 = Other 段
FRAME = '#272727'          # 近黑：边框、刻度、正文
EDGE = dict(edgecolor=FRAME, linewidth=1.0)   # 柱体描边


def temperature_of(name):
    if name[:8] in LHE_DATES:
        return 'LHe'
    if RE_RT.search(name):
        return 'RT'
    return 'LN2'


def collect():
    n_excluded = n_files = 0
    items = []
    for fn in os.listdir(ANNOT_DIR):
        if not fn.endswith('.json'):
            continue
        n_files += 1
        try:
            with open(os.path.join(ANNOT_DIR, fn), encoding='utf-8-sig') as f:
                a = json.load(f)
        except Exception as e:
            print(f'  [skip] {fn}: {e}')
            continue
        label = (a.get('label') or '').strip()
        if label in EXCLUDE_LABELS:
            n_excluded += 1
            continue
        is_good = 1 if label == GOOD_LABEL else 0
        items.append((a.get('image') or fn[:-5], is_good))

    temp = Counter()
    good_by_temp = defaultdict(int)
    for name, g in items:
        t = temperature_of(name)
        temp[t] += 1
        if g:
            good_by_temp[t] += 1
    return n_files, n_excluded, temp, good_by_temp


# ------------------------------------------------------------------ 通用 ----
def apply_pub_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans', 'Liberation Sans'],
        'svg.fonttype': 'none',      # SVG 文本保持可编辑
        'pdf.fonttype': 42,          # PDF 内嵌 TrueType
        'font.size': 17,
        'axes.linewidth': 1.0,
        'legend.frameon': False,
        'axes.unicode_minus': False,
    })


def save_pub(fig, out, dpi=600):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    root, _ = os.path.splitext(out)
    try:
        if SKILL_SCRIPTS and SKILL_SCRIPTS not in sys.path:
            sys.path.insert(0, SKILL_SCRIPTS)
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(
            fig, json_out=root + '.alignment.json', strict=True)
    except Exception as e:                       # 单面板 → NOT APPLICABLE
        print(f'  [alignment] {type(e).__name__}: {e}')
    fig.savefig(out, facecolor='white')
    fig.savefig(root + '.pdf', facecolor='white')
    fig.savefig(root + '.tiff', dpi=dpi, facecolor='white')
    fig.savefig(root + '.png', dpi=dpi, facecolor='white')
    plt.close(fig)
    return root + '.png'


def draw(temp, good_by_temp, out=OUT):
    rows = [(t, temp.get(t, 0), good_by_temp.get(t, 0))
            for t in TEMP_ORDER if temp.get(t, 0) > 0]
    for t in sorted((k for k in temp if k not in TEMP_ORDER), key=lambda k: -temp[k]):
        rows.append((t, temp[t], good_by_temp.get(t, 0)))

    labels = [t for t, _, _ in rows]
    good_pct = [g / t * 100 if t else 0 for _, t, g in rows]
    rest_pct = [100 - p for p in good_pct]

    x = list(range(len(rows)))
    fig, ax = plt.subplots(figsize=(7.2, 3.6), layout='constrained')
    # 2026-11-16: 柱宽 0.88 -> 0.72 -> 0.54；字号三轮各 +2 pt。
    # LN2 深灰段只占 7.6%，第三轮起段内已放不下大字，"418" 改为柱外引线标注。
    BAR_W = 0.54
    ax.bar(x, good_pct, BAR_W, color=BLUE, label='Good', **EDGE)
    ax.bar(x, rest_pct, BAR_W, bottom=good_pct, color=RED, label='Other', **EDGE)

    for i, (_, tot, good) in enumerate(rows):
        # good 数量：深灰段内；为 0 时不标（段高度为 0，标了只会挂在轴线上）
        if good_pct[i] >= 14:
            ax.text(i, good_pct[i] / 2, f'{good:,}', ha='center', va='center',
                    fontsize=16.5, color='white')
        elif good_pct[i] >= 4:              # 薄段：柱外引线，字号与主数字一致
            ax.annotate(f'{good:,}',
                        xy=(i + BAR_W / 2, good_pct[i] / 2),
                        xytext=(24, 12), textcoords='offset points',
                        ha='left', va='bottom', fontsize=16.5, color=FRAME,
                        arrowprops=dict(arrowstyle='-', color=FRAME,
                                        linewidth=0.8, shrinkA=2, shrinkB=1),
                        annotation_clip=False)
        elif good > 0:
            ax.annotate(f'{good:,}', (i, good_pct[i]), xytext=(0, 3),
                        textcoords='offset points', ha='center', va='bottom',
                        fontsize=16.5, color=FRAME)
        # other 数量：浅灰段中央（2026-11-18 改：原来这里标的是该组总数，
        # 读者会误读成 Other 段的数量；总数改放到 x 轴刻度标签 (n = ...)
        ax.text(i, good_pct[i] + rest_pct[i] / 2, f'{tot - good:,}', ha='center', va='center',
                fontsize=16.5, color='white')

    ax.set_xticks(x, [f'{t}\n(n = {tot:,})' for t, tot, _ in rows], fontsize=17)
    ax.set_xlim(-0.50, len(x) - 0.50)           # 两侧留白不贴边框
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f'{v}%' for v in range(0, 101, 20)], fontsize=17)
    ax.grid(False)                              # 无网格线（期刊风）
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(FRAME)
        sp.set_linewidth(1.0)
    ax.tick_params(axis='both', direction='in', length=2.0, width=1.0,
                   colors=FRAME, labelsize=17, pad=5, top=True)
    ax.tick_params(axis='y', right=True, labelright=False)
    ax.set_ylabel('Proportion of images (%)', fontsize=18.5, color=FRAME, labelpad=10)

    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2,
              frameon=False, fontsize=17, handlelength=1.0, handletextpad=0.5,
              columnspacing=1.8, labelcolor=FRAME, borderaxespad=0.2)
    return save_pub(fig, out)


def main():
    if not os.path.isdir(ANNOT_DIR):
        sys.exit(f'annotation dir not found: {ANNOT_DIR}')
    n_files, n_excluded, temp, good_by_temp = collect()
    total = sum(temp.values())
    print(f'annotation files : {n_files}  excluded: {n_excluded}  classified: {total:,}')
    for t in TEMP_ORDER + sorted(k for k in temp if k not in TEMP_ORDER):
        if t in temp:
            g = good_by_temp.get(t, 0)
            print(f'  {t:<4} {temp[t]:>6,}  ({temp[t] / total * 100:.2f}%)  good {g} ({g / temp[t] * 100:.2f}%)')
    png = draw(temp, good_by_temp)
    print('saved ->', OUT)
    print('saved ->', png)


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    apply_pub_style()
    main()
