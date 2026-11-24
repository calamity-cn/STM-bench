# -*- coding: utf-8 -*-
"""
redraw_metal_surface_bars.py —— 数据实时版（期刊样式重构 2026-11-13）

图 1  material_bars : good vs total 分组柱（按材料，对应统计.xlsx「By material」）
图 2  surface_bars  : 柱（total，左轴）+ 折线（good 占比，右轴），（对应「By surface」）

统计口径（与 SVG 原版一致）：
  - 样本 = good + useless + 坏图（不确定/未分类排除）
  - 金属与晶面从图片文件名解析：-Au(111) / -Au111 / -Cu(110) 等；
    文件名里没有「金属+晶面」标记的一律计为 Graphite (HOPG)。

期刊契约（Nature-family 风格）：
  - 双栏宽 183 mm (7.2 in)，Arial，SVG 文本保持可编辑（fonttype='none'）
  - 无网格线，四边闭合 1.0 pt 框，刻度朝内
  - 字号与 temperature_bars 统一：刻度 17 pt，轴标题 18.5 pt，柱内数字 16.5 pt
  - 双轴图不用图例：左/右轴标题直接标识两条序列
  - 每次 save 前跑单面板对齐门（单面板返回 NOT APPLICABLE，记录 JSON）

运行: python redraw_metal_surface_bars.py
输出: figures/new/material_bars.{svg,pdf,png} + figures/new/surface_bars.{svg,pdf,png}
"""
import os
import re
import sys
import json
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANNOT_DIR = os.path.join(BASE, 'STM Annotation_sys', 'data', 'annotations')
OUT_MATERIAL = os.path.join(BASE, 'figures', 'new', 'material_bars.svg')
OUT_SURFACE = os.path.join(BASE, 'figures', 'new', 'surface_bars.svg')
SKILL_SCRIPTS = os.environ.get('FIGURE_QA_SCRIPTS', '')

GOOD_LABEL = '好图片'
USELESS_LABEL = '无用图像'
EXCLUDE_LABELS = {'不确定', '未分类'}

# 金属+晶面解析：要求金属后紧跟 (111) 或 111 形式的晶面；
# 只有金属没有晶面（如 -Au_1_after_SA）视为无金属标签 → Graphite
RE_SURFACE = re.compile(r'-(Au|Cu|Ag)\s*\(?\s*(\d{2,3})\s*\)?')

# 红蓝配色（2026-11-18 用户要求）：蓝 = good/share，红 = total/other
BLUE = '#2F6FB0'           # 蓝：好图 / 占比折线
RED = '#C4433B'            # 红：总数 / 其余段
FRAME = '#272727'          # 近黑：边框、刻度、正文
EDGE = dict(edgecolor=FRAME, linewidth=1.0)   # 柱体描边

# 字号缩放（--font-scale，默认 1.0）：Fig. 5 已改为三面板等宽叠放、同倍放大，
# 源图保持 1.0 即可与温度图字号一致；此参数仅备单独重出图时调整。
FS = 1.0


def fs(v):
    return round(v * FS, 1)


def _parse_font_scale():
    """--font-scale X（默认 1.0）；解析后从 sys.argv 移除，避免污染其他参数。"""
    scale = 1.0
    if '--font-scale' in sys.argv:
        i = sys.argv.index('--font-scale')
        scale = float(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    return scale


def collect():
    n_excluded = n_files = 0
    items = []                            # (filename, is_good)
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

    mat, surf = Counter(), Counter()
    good_by_mat, good_by_surf = defaultdict(int), defaultdict(int)
    for name, g in items:
        m = RE_SURFACE.search(name)
        if m:
            material, face = m.group(1), m.group(2)
            surface = f'{material}({face})'
        else:
            material = surface = 'Graphite'
        mat[material] += 1
        surf[surface] += 1
        if g:
            good_by_mat[material] += 1
            good_by_surf[surface] += 1
    return n_files, n_excluded, mat, surf, good_by_mat, good_by_surf


# ------------------------------------------------------------------ 通用 ----
def apply_pub_style():
    """Nature-family 期刊样式：Arial、细边框、朝内刻度、无图例框。"""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans', 'Liberation Sans'],
        'svg.fonttype': 'none',      # SVG 文本保持可编辑
        'pdf.fonttype': 42,          # PDF 内嵌 TrueType
        'font.size': fs(17),
        'axes.linewidth': 1.0,
        'legend.frameon': False,
        'axes.unicode_minus': False,
    })


def pub_axes(ax, right_ticks=True, top_ticks=True):
    """闭合黑框 + 朝内刻度；网格一律不画。"""
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(FRAME)
        sp.set_linewidth(1.0)
    ax.tick_params(axis='both', direction='in', length=2.5, width=1.0,
                   colors=FRAME, labelsize=fs(17), pad=5, top=top_ticks)
    ax.tick_params(axis='y', right=right_ticks, labelright=False)


def save_pub(fig, out, dpi=600):
    """导出三件套；导出前跑渲染级单面板对齐门并记录 JSON。"""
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


# ------------------------------------------------------- 图 1：按材料 ------
def draw_material(mat, good_by_mat, out=OUT_MATERIAL):
    rows = sorted(mat.items(), key=lambda kv: -kv[1])
    labels = [m for m, _ in rows]
    totals = [v for _, v in rows]
    goods = [good_by_mat.get(m, 0) for m in labels]

    x = range(len(labels))
    w = 0.44
    fig, ax = plt.subplots(figsize=(7.2, 3.5), layout='constrained')
    ax.bar([i - w / 2 - 0.01 for i in x], goods, w, color=BLUE,
           label='Good', **EDGE)
    ax.bar([i + w / 2 + 0.01 for i in x], totals, w, color=RED,
           label='Total', **EDGE)

    # 极小值（如 Graphite 的 4 张）柱高不足 1 px，标签需抬离轴线，否则像是压在刻度线上
    ytop = max(totals)
    lab_floor = ytop * 0.012
    for i, (g, t) in enumerate(zip(goods, totals)):
        ax.text(i - w / 2 - 0.01, max(g, lab_floor), f'{g:,}', ha='center', va='bottom',
                fontsize=fs(16.5), color=FRAME)
        ax.text(i + w / 2 + 0.01, max(t, lab_floor), f'{t:,}', ha='center', va='bottom',
                fontsize=fs(16.5), color=FRAME)

    ax.set_xlim(-0.50, len(labels) - 0.50)      # 柱间距收窄
    pub_axes(ax)
    ax.set_xticks(list(x), labels, fontsize=fs(17))
    ax.set_ylim(0, ytop * 1.17)                 # 大字号柱顶数字需更多余量
    ax.set_yticks(range(0, int(max(totals)) + 1, 1000))
    ax.set_ylabel('Images', fontsize=fs(18.5), color=FRAME, labelpad=10)
    ax.legend(loc='upper right', fontsize=fs(17), labelcolor=FRAME,
              handlelength=1.1, handletextpad=0.6)
    return save_pub(fig, out)


# ------------------------------------------------------- 图 2：按晶面 ------
def draw_surface(surf, total, out=OUT_SURFACE):
    rows = sorted(surf.items(), key=lambda kv: -kv[1])
    labels = [s for s, _ in rows]
    vals = [v for _, v in rows]
    pct = [v / total * 100 for v in vals]

    x = list(range(len(labels)))
    fig, ax = plt.subplots(figsize=(7.2, 3.5), layout='constrained')
    ax.bar(x, vals, 0.86, color=RED, **EDGE)
    vmax = max(vals)
    for i, v in enumerate(vals):
        if v > vmax * 0.12:                       # 数量写柱内（浅灰底，黑字）
            ax.text(i, v * 0.50, f'{v:,}', ha='center', va='center',
                    fontsize=fs(16.5), color='white')
        else:                                     # 矮柱：抬到标记点上方
            ax.annotate(f'{v:,}', (i, v), xytext=(0, fs(6)), textcoords='offset points',
                        ha='center', va='bottom', fontsize=fs(16.5), color=FRAME)

    ax2 = ax.twinx()
    ax2.plot(x, pct, color=BLUE, linewidth=1.8, marker='o', markersize=5.5,
             markerfacecolor=BLUE, markeredgecolor=BLUE, markeredgewidth=1.2,
             zorder=5, clip_on=False)

    pub_axes(ax, right_ticks=False)               # 右侧刻度交给 ax2，避免错位
    ax.set_xticks(x, labels, fontsize=fs(17), rotation=20,
                  ha='right', rotation_mode='anchor')   # 1.5x 字号下横排会粘连
    ax.set_ylim(0, max(vals) * 1.12)
    ax.set_xlim(-0.52, len(x) - 0.30)             # 柱距收窄；右侧留白给百分比标签
    ax.set_yticks(range(0, int(max(vals)) + 1, 1000))
    ax.set_ylabel('Total images', fontsize=fs(18.5), color=FRAME, labelpad=10)

    ax2.set_ylim(0, max(pct) * 1.18)
    ax2.set_yticks(range(0, 81, 20))
    ax2.set_yticklabels([str(v) for v in range(0, 81, 20)], fontsize=fs(17))
    ax2.tick_params(axis='y', direction='in', length=2.5, width=1.0,
                    colors=BLUE, labelsize=fs(17), pad=5, right=True, left=False)
    ax2.spines[['top', 'left', 'bottom']].set_visible(False)
    ax2.spines['right'].set_visible(True)
    ax2.spines['right'].set_color(FRAME)
    ax2.spines['right'].set_linewidth(1.0)
    ax2.set_ylabel('Share of corpus (%)', fontsize=fs(18.5), color=BLUE, labelpad=10)

    # 百分比标签：短引线牵到点旁；末尾两点数值低、贴轴，标签挂到点右上更高处
    # （1.5x 字号下原偏移会与 "193"/"61" 柱顶数字相撞）
    for i, p in enumerate(pct):
        tail = (i >= len(pct) - 2)
        ax2.annotate(f'{p:.1f}', (i, p),
                     xytext=(fs(28), fs(18)) if tail else (fs(13), fs(14)), textcoords='offset points',
                     fontsize=fs(16.5), color=BLUE,
                     ha='left', va='center' if tail else 'bottom',
                     arrowprops=dict(arrowstyle='-', color=BLUE, linewidth=0.7,
                                     shrinkA=3, shrinkB=3),
                     annotation_clip=False)
    return save_pub(fig, out)


def main():
    if not os.path.isdir(ANNOT_DIR):
        sys.exit(f'annotation dir not found: {ANNOT_DIR}')
    n_files, n_excluded, mat, surf, g_mat, g_surf = collect()
    total = sum(mat.values())
    print(f'annotation files : {n_files}  excluded: {n_excluded}  classified: {total:,}')
    print('by material:')
    for m, v in sorted(mat.items(), key=lambda kv: -kv[1]):
        print(f'  {m:<12} {v:>6,}  ({v / total * 100:.2f}%)  good {g_mat.get(m, 0)}')
    print('by surface:')
    for s, v in sorted(surf.items(), key=lambda kv: -kv[1]):
        print(f'  {s:<12} {v:>6,}  ({v / total * 100:.2f}%)')
    p1 = draw_material(mat, g_mat)
    p2 = draw_surface(surf, total)
    print('saved ->', p1)
    print('saved ->', p2)


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FS = _parse_font_scale()
    print(f'font scale = {FS}')
    apply_pub_style()
    main()
