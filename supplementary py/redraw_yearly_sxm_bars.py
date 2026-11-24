# -*- coding: utf-8 -*-
"""
redraw_yearly_sxm_bars.py
按年份统计 .sxm 扫描文件数量的柱状图（数据为人工提供的总量，非实时统计；
数据更新时改下面的 DATA 列表再运行即可）。

运行: python redraw_yearly_sxm_bars.py
输出: figures/yearly_sxm_bars.png
"""
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, 'figures', 'yearly_sxm_bars.png')

# 年份 -> sxm 数量（人工提供；新增年份直接往后加）
DATA = [
    ('2021', 3469),
    ('2022', 8482),
    ('2023', 8109),
    ('2024', 11878),
    ('2025', 10249),
    ('2026', 14059),
]

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

total = sum(n for _, n in DATA)

fig = plt.figure(figsize=(14, 8))
fig.patch.set_facecolor('white')
fig.text(0.045, 0.955, 'SXM Scan Files per Year',
         fontsize=23, fontweight='bold', color='#1A2332', va='top')
fig.text(0.045, 0.905,
         f'{total:,} scans in total across {len(DATA)} years · counts provided by lab inventory',
         fontsize=12.5, color='#5B6B7B', va='top')

ax = fig.add_axes([0.09, 0.12, 0.87, 0.68])
years = [y for y, _ in DATA]
values = [n for _, n in DATA]
vmax = max(values)

bars = ax.bar(range(len(DATA)), values, width=0.62, color='#3E6FA5', zorder=3)
# 最高的年份用强调色
for rect, (y, n) in zip(bars, DATA):
    if n == vmax:
        rect.set_color('#B03A2E')

ax.set_ylim(0, vmax * 1.22)
ax.set_xticks(range(len(DATA)))
ax.set_xticklabels(years, fontsize=14, color='#1A2332')
ax.tick_params(axis='y', labelsize=10.5, colors='#94A3B8', length=0)
ax.grid(axis='y', color='#E3EAF0', linewidth=1, zorder=0)
for spine in ax.spines.values():
    spine.set_visible(False)

for rect, (y, n) in zip(bars, DATA):
    x = rect.get_x() + rect.get_width() / 2
    ax.text(x, n + vmax * 0.115, f'{n:,}', ha='center', va='bottom',
            fontsize=14.5, fontweight='bold', color='#1A2332')
    ax.text(x, n + vmax * 0.03, f'{n / total * 100:.1f}%', ha='center',
            va='bottom', fontsize=11.5, fontweight='bold', color='#B03A2E')

fig.text(0.045, 0.035,
         f'Note: share = share of {total:,} total scans. Red bar = the most productive year ({years[values.index(vmax)]}, {vmax:,} scans).',
         fontsize=11, color='#94A3B8', va='center')

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=200, facecolor='white',
            bbox_inches='tight', pad_inches=0.18)
plt.close(fig)
print(f'total {total:,} scans | saved -> {OUT}')
