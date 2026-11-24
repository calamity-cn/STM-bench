# -*- coding: utf-8 -*-
"""
redraw_classification_pie.py
用 matplotlib 重绘 STM 图片分类饼图 —— **数据实时版**：
每次运行都从标注系统 data/annotations/ 重新统计，标注越多图越新，无需改代码。

口径与标注系统完全一致（AnnotationManager / ImageOrganizer）：
  - good    = 主标签「好图片」
  - useless = 主标签「无用图像」
  - 不确定 / 未分类 → 不计入（数量打印在控制台、写进脚注）
  - 坏图    = bad_categories（去重、按登记顺序排序、'+' 组合命名）；
              bad_categories 为空时用主标签兜底

运行: python redraw_classification_pie.py
输出: figures/classification_pie.svg + .pdf（矢量，文字转路径）+ 控制台统计摘要
      不含图注——图注由论文排版时另加。
"""
import os
import sys
import json
import math
import datetime

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 标注数据目录（本机副本）；换电脑/换目录只改这一行
ANNOT_DIR = os.path.join(BASE, 'STM Annotation_sys', 'data', 'annotations')
OUT = os.path.join(BASE, 'figures', 'new', 'classification_pie.svg')

GOOD_LABEL = '好图片'
USELESS_LABEL = '无用图像'
EXCLUDE_LABELS = {'不确定', '未分类'}          # 不计入统计
COMBO_SEP = '+'
OTHER_THRESHOLD = 0.01                          # 占比 <1% 并入 other

# 坏图类别登记顺序与中英映射（与 Config.BAD_IMAGE_CATEGORIES 一致）
BAD_CATEGORIES = [
    ('仪器故障', 'instrument_failure'),
    ('噪音过大', 'excessive_noise'),
    ('针尖问题', 'tip_problem'),
    ('漂移', 'drift'),
    ('图像模糊', 'blurry_image'),
    ('不稳定', 'unstable'),
]
ZH2EN = dict(BAD_CATEGORIES)
ORDER = {zh: i for i, (zh, _) in enumerate(BAD_CATEGORIES)}

# 已知类别的配色（新出现的组合自动从备选色板取色）
KNOWN_COLORS = {
    'good': '#2E8F6E', 'useless': '#A9B2BA', 'other': '#B7BEC4',
    'blurry_image': '#E8735A',
    'excessive_noise+blurry_image': '#C13A2E',
    'blurry_image+unstable': '#B03A2E',
    'excessive_noise+blurry_image+unstable': '#9E3039',
    'excessive_noise': '#F2A987',
    'tip_problem+blurry_image': '#D95F4D',
    'drift+blurry_image': '#DA8268',
    'unstable': '#F0B48E',
    'instrument_failure': '#A93226',
    'tip_problem': '#C96F5F',
}
FALLBACK_COLORS = [
    '#D96A50', '#3977A8', '#55A868', '#8A6BBE',
    '#E0A43A', '#4EAAA1', '#CE6A9B', '#6F7FBA',
    '#9B6A43', '#7F9D45', '#D47742', '#587D8A',
    '#B35C73', '#7892C2', '#A68A36', '#6A9B78',
]


# ---------------------------------------------------------------- 统计 ----
def normalize_categories(bad_categories, label):
    """整理坏图类别：过滤排除项 + 去重 + 按 Config 登记顺序排序。

    ⚠️ 必须按 Config.BAD_IMAGE_CATEGORIES 顺序拼组合名——实测归档文件夹
    （data/images/bad/）真名就是该顺序（excessive_noise+blurry_image 等）。
    """
    raw = [c for c in (bad_categories or []) if c]
    if not raw and label and label not in EXCLUDE_LABELS and label != GOOD_LABEL:
        raw = [label]
    seen = []
    for c in raw:
        if c in EXCLUDE_LABELS or c == GOOD_LABEL:
            continue
        if c not in seen:
            seen.append(c)
    return sorted(seen, key=lambda c: (ORDER.get(c, len(ORDER)), c))


def collect_stats():
    n_good = n_useless = n_excluded = 0
    bad_counter = {}
    files = [f for f in os.listdir(ANNOT_DIR) if f.endswith('.json')]
    for fn in files:
        try:
            with open(os.path.join(ANNOT_DIR, fn), encoding='utf-8-sig') as f:
                a = json.load(f)
        except Exception as e:                       # 坏文件不计入并提示
            print(f'  [skip] {fn}: {e}')
            continue
        label = (a.get('label') or '').strip()
        if label == GOOD_LABEL:
            n_good += 1
        elif label == USELESS_LABEL:
            n_useless += 1
        elif label in EXCLUDE_LABELS:
            n_excluded += 1
        else:
            cats = normalize_categories(a.get('bad_categories'), label)
            if not cats:
                n_excluded += 1                      # 无有效坏图类别 → 未分类
                continue
            folder = COMBO_SEP.join(ZH2EN.get(c, c) for c in cats)
            bad_counter[folder] = bad_counter.get(folder, 0) + 1
    return n_good, n_useless, n_excluded, bad_counter, len(files)


# ---------------------------------------------------------------- 画图 ----
def draw(n_good, n_useless, n_excluded, bad_counter, out=OUT):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    total = n_good + n_useless + sum(bad_counter.values())

    # 排序：good、useless 在前；坏图按数量降序；<1% 并入 other
    bad_sorted = sorted(bad_counter.items(), key=lambda kv: -kv[1])
    main, other_items = [], []
    for name, n in bad_sorted:
        (main if n / total >= OTHER_THRESHOLD else other_items).append((name, n))
    n_other = sum(n for _, n in other_items)
    rows = [('good', n_good), ('useless', n_useless)] + main
    if n_other:
        rows.append(('other', n_other))

    # 配色（新组合自动取备选色）
    colors, fb = [], 0
    for name, _ in rows:
        if name in KNOWN_COLORS:
            colors.append(KNOWN_COLORS[name])
        else:
            colors.append(FALLBACK_COLORS[fb % len(FALLBACK_COLORS)])
            fb += 1

    # 外环短名（参考图风格：环外只放短名，百分比在环内）
    SHORT = {
        'good': 'Good', 'useless': 'Useless', 'other': 'Other',
        'blurry_image': 'Blur',
        'excessive_noise+blurry_image': 'Noise + blur',
        'blurry_image+unstable': 'Blur + unstable',
        'excessive_noise+blurry_image+unstable': 'Noise + blur + unstable',
        'excessive_noise': 'Noise',
        'tip_problem+blurry_image': 'Tip + blur',
        'drift+blurry_image': 'Drift + blur',
        'unstable': 'Unstable',
        'instrument_failure': 'Instrument',
        'tip_problem': 'Tip',
    }

    # 外环顺序：坏图（大到小）→ good → useless，从 12 点顺时针
    bad_rows = [(nm, n, c) for (nm, n), c in zip(rows, colors)
                if nm not in ('good', 'useless')]
    seq = bad_rows + [('good', n_good, colors[0]), ('useless', n_useless, colors[1])]
    n_bad = sum(n for _, n, _ in bad_rows)

    # 矢量输出：文字一律转路径，期刊/Word 里不依赖系统字体
    plt.rcParams['svg.fonttype'] = 'path'
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['font.size'] = 17
    fig = plt.figure(figsize=(12.8, 8.6))
    fig.patch.set_facecolor('white')
    ax = fig.add_axes([0.005, 0.005, 0.99, 0.99])
    ax.set_aspect('equal')

    # ---- 内环：好图 / 无用 / 坏图 ----
    IN_COL = {'bad': '#7E2A25', 'good': '#2E8F6E', 'useless': '#9AA7B2'}
    w_in, _ = ax.pie([n_bad, n_good, n_useless], radius=0.66, startangle=90,
                     counterclock=False,
                     colors=[IN_COL['bad'], IN_COL['good'], IN_COL['useless']],
                     wedgeprops=dict(width=0.26, edgecolor='white', linewidth=2))

    # ---- 外环：坏图按归档类别细分 ----
    w_out, _ = ax.pie([n for _, n, _ in seq], radius=1.02, startangle=90,
                      counterclock=False, colors=[c for _, _, c in seq],
                      wedgeprops=dict(width=0.32, edgecolor='white', linewidth=2))

    # 角度自己算：matplotlib 的 theta1/theta2 会绕回 0–360，做差会变负数
    def geometry(items):
        a = 90.0
        out = []
        for name, n, col in items:
            sweep = 360.0 * n / total
            out.append({'name': name, 'n': n, 'col': col, 'sweep': sweep,
                        'mid': a - sweep / 2.0})
            a -= sweep
        return out

    out_geo = geometry(seq)
    in_geo = geometry([('Bad images', n_bad, IN_COL['bad']),
                       ('Good images', n_good, IN_COL['good']),
                       ('Useless', n_useless, IN_COL['useless'])])

    # 外环百分比：切向排布；太窄（<18°）的改挂到环外名称后
    tiny_pct = {}
    for k, g in enumerate(out_geo):
        pct = g['n'] / total * 100
        # good 的百分比已经写在内环绿色段里，外环不再重复
        if g['name'] == 'good':
            continue
        if g['sweep'] < 18.0:
            tiny_pct[k] = pct
            continue
        rad = math.radians(g['mid'])
        rot = (g['mid'] + 90) % 360
        if 90 < rot <= 270:
            rot -= 180
        elif rot > 270:
            rot -= 360
        ax.text(0.86 * math.cos(rad), 0.86 * math.sin(rad), f'{pct:.1f}%',
                ha='center', va='center', rotation=rot, rotation_mode='anchor',
                fontsize=16, fontweight='bold', color='white', zorder=5)

    # 内环：百分比 + 组名。单子类组（good/useless）只标百分比，
    # 名称留给环外标签（避免内外重复）；太窄的连百分比也挂到环外
    single_child = {'Good images', 'Useless'}
    for g in in_geo:
        if g['sweep'] < 15.0:
            continue
        ang = g['mid']
        # 大扇区：若正下方落在扇区内，就把标签吸到正下方（环带在该处最宽，
        # 否则像 91.2% 这种斜向位置会把 "Bad images" 的尾字母顶出环带）
        if g['sweep'] >= 60 and (ang - g['sweep'] / 2) <= -90.0 <= (ang + g['sweep'] / 2):
            ang = -90.0
        rad = math.radians(ang)
        x, y = 0.53 * math.cos(rad), 0.53 * math.sin(rad)
        pct = f"{g['n'] / total * 100:.1f}%"
        if g['name'] in single_child:
            ax.text(x, y, pct, ha='center', va='center',
                    fontsize=15.5, fontweight='bold', color='white', zorder=5)
        elif g['sweep'] >= 60:
            ax.text(x, y + 0.058, pct, ha='center', va='center',
                    fontsize=20, fontweight='bold', color='white', zorder=5)
            ax.text(x, y - 0.062, g['name'], ha='center', va='center',
                    fontsize=13.2, color='white', zorder=5)
        else:
            ax.text(x, y, pct, ha='center', va='center',
                    fontsize=15.5, fontweight='bold', color='white', zorder=5)

    # ---- 环外短名 + 折线引线 ----
    entries = {'right': [], 'left': []}
    for k, g in enumerate(out_geo):
        rad = math.radians(g['mid'])
        side = 'right' if math.cos(rad) >= 0 else 'left'
        entries[side].append({'rad': rad, 'sa': math.sin(rad), 'k': k,
                              'name': SHORT.get(g['name'], g['name'])})

    GAP, R_LAB, R_OUT, Y_TOP, Y_BOT = 0.200, 1.32, 1.075, 1.44, -1.46
    for side, items in entries.items():
        items.sort(key=lambda d: d['sa'])
        ys = []
        for d in items:
            y = d['sa'] * R_LAB
            if ys and y < ys[-1] + GAP:
                y = ys[-1] + GAP
            ys.append(y)
        # 越界则整体平移回可视范围（顶部最容易溢出）
        if ys and ys[-1] > Y_TOP:
            shift = Y_TOP - ys[-1]
            ys = [y + shift for y in ys]
        if ys and ys[0] < Y_BOT:
            shift = Y_BOT - ys[0]
            ys = [y + shift for y in ys]

        for d, y in zip(items, ys):
            ca, sa = math.cos(d['rad']), math.sin(d['rad'])
            ax.plot([ca, R_OUT * ca, 1.16 * ca, math.copysign(R_LAB - 0.06, ca)],
                    [sa, R_OUT * sa, 1.16 * sa, y],
                    color='#8E9BA7', linewidth=1.1, solid_capstyle='round',
                    clip_on=False, zorder=1)
            txt = d['name']
            if d['k'] in tiny_pct:
                txt += f'  {tiny_pct[d["k"]]:.1f}%'
            ax.text(math.copysign(R_LAB, ca), y, txt,
                    ha='left' if side == 'right' else 'right', va='center',
                    fontsize=18, color='#1A2332', clip_on=False, zorder=6)

    # ---- 中心总数 ----
    ax.text(0, 0.11, f'{total:,}', ha='center', va='center',
            fontsize=38, fontweight='bold', color='#1A2332', zorder=6)
    ax.text(0, -0.19, 'classified\nscans', ha='center', va='center',
            fontsize=14, color='#5B6B7B', linespacing=1.2, zorder=6)

    ax.set_xlim(-2.86, 2.04)
    ax.set_ylim(-1.62, 1.62)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    root, _ = os.path.splitext(out)
    fig.savefig(out, facecolor='white')                    # 矢量 SVG
    fig.savefig(root + '.pdf', facecolor='white')          # 期刊常用的 PDF 版本
    fig.savefig(root + '.png', dpi=600, facecolor='white') # 高分辨率位图（插入 Word 用）
    plt.close(fig)
    return root + '.png'


def main():
    if not os.path.isdir(ANNOT_DIR):
        sys.exit(f'annotation dir not found: {ANNOT_DIR}')
    n_good, n_useless, n_excluded, bad_counter, n_files = collect_stats()
    total = n_good + n_useless + sum(bad_counter.values())
    print(f'annotation files : {n_files}')
    print(f'good             : {n_good}')
    print(f'useless          : {n_useless}')
    print(f'bad categories   : {len(bad_counter)} kinds, {sum(bad_counter.values())} imgs')
    for name, n in sorted(bad_counter.items(), key=lambda kv: -kv[1]):
        print(f'  {name:<48} {n:>6,}')
    print(f'excluded         : {n_excluded} (uncertain / uncategorized)')
    print(f'total in chart   : {total:,}')
    out = sys.argv[1] if len(sys.argv) > 1 else OUT
    pdf = draw(n_good, n_useless, n_excluded, bad_counter, out)
    print('saved ->', out)
    print('saved ->', pdf)


if __name__ == '__main__':
    main()
