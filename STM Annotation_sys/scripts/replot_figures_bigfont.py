# -*- coding: utf-8 -*-
"""重排三张统计图：正文字号放大到原来的 2 倍，画布同步放大以保证不拥挤。

思路
----
* 字号“翻倍”按**相对画幅**衡量：两张图缩到同一显示宽度时，新图文字高度应为旧图 2 倍。
* 文字变大后标签必然变长，因此：长标题拆两行；柱状图的值标签改为“数值 + 灰字补充”两行；
  温度图由竖柱改横条，避免三个长类别标签挤在一行。
* 标题本身在原图里已接近画幅宽度，再翻倍会溢出，故标题做到 ~1.8x（已是画幅上限）。

输出（写到 benchmark/figures/，不覆盖原图）：
    feature_label_correlation_v2.png
    metal_surface_bars_v2.png
    temperature_bars_v2.png
"""
import os
import csv
import math
import importlib.util

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(os.path.dirname(BASE), "figures")
MATRIX = os.path.join(BASE, "data", "reports", "feature_label_matrix.csv")

INK = "#1F2A36"
BODY = "#2B3A47"
MUTED = "#6B7A8A"
HEAD = "#56646F"
GRID = "#E4EAEF"
AXIS = "#B9C4CF"
GREEN = "#2E7D6B"
RED = "#C0392B"
GRAY = "#C7D0D8"

plt.rcParams.update({
    "font.family": "Arial",
    "text.color": INK,
    "axes.labelcolor": "#43525F",
    "xtick.color": "#43525F",
    "ytick.color": "#43525F",
    "axes.edgecolor": AXIS,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


# ---------------------------------------------------------------- 数据
def load_module():
    spec = importlib.util.spec_from_file_location(
        "flc", os.path.join(BASE, "scripts", "feature_label_correlation.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def compute_correlation(m):
    rows = list(csv.DictReader(open(MATRIX, encoding="utf-8")))
    y = np.array([int(r["is_good"]) for r in rows])
    out = []
    for feat in m.FEATURES_33:
        mask = np.array([rows[i][feat] != "" for i in range(len(rows))], bool)
        vals = [float(rows[i][feat]) if rows[i][feat] != "" else math.nan
                for i in np.flatnonzero(mask)]
        x, yy = np.array(vals), y[mask]
        ok = np.isfinite(x)
        x, yy = x[ok], yy[ok]
        if len(x) < 30 or yy.min() == yy.max() or np.std(x) == 0:
            continue
        r = float(np.corrcoef(x, yy)[0, 1])
        auc = float(m.auc_rank(x[yy == 1], x[yy == 0]))
        p = float(m.p_from_r(r, len(x)))
        ter = [float(v) for v in m.tercile_good_rates(x, yy)]
        out.append(dict(feat=feat, r=r, p=p, auc=auc, ter=ter))
    out.sort(key=lambda d: -abs(d["r"]))
    return out, len(y), float(y.mean())


# ---------------------------------------------------------------- 图 1
def fig_correlation():
    m = load_module()
    data, n, base = compute_correlation(m)
    k = len(data)

    fig = plt.figure(figsize=(15.0, 15.2))
    L, B, W, H = 0.300, 0.150, 0.225, 0.700

    ax = fig.add_axes([L, B, W, H])
    axT = fig.add_axes([0.548, B, 0.440, H])

    for i, d in enumerate(data):
        sig = d["p"] < 0.05
        c = (GREEN if d["r"] > 0 else RED) if sig else GRAY
        ax.barh(i, d["r"], height=0.62, color=c, edgecolor="none")

    ax.set_ylim(-0.65, k - 0.35)
    ax.set_xlim(-0.17, 0.07)
    ax.set_yticks(np.arange(k))
    ax.set_yticklabels([d["feat"] for d in data], fontsize=18)
    ax.tick_params(axis="y", length=0, pad=12)
    ax.set_xticks([-0.15, -0.10, -0.05, 0.0, 0.05])
    ax.set_xticklabels(["-0.15", "-0.10", "-0.05", "0.00", "+0.05"], fontsize=18)
    ax.tick_params(axis="x", length=4, pad=8)
    ax.axvline(0, color="#8C9AA8", lw=1.3)
    ax.xaxis.grid(True, color=GRID, lw=1.0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)

    axT.set_ylim(-0.65, k - 0.35)
    axT.set_xlim(0, 1)
    axT.axis("off")
    for i, d in enumerate(data):
        ns = " (ns)" if d["p"] >= 0.05 else ""
        axT.text(0.010, i, "%+.4f%s" % (d["r"], ns), fontsize=18, va="center", color=BODY)
        axT.text(0.300, i, "%.3f" % d["auc"], fontsize=18, va="center", color=BODY)
        lo, hi = d["ter"][0], d["ter"][2]
        s = "%s → %s" % ("–" if math.isnan(lo) else "%.1f%%" % (lo * 100),
                         "–" if math.isnan(hi) else "%.1f%%" % (hi * 100))
        axT.text(0.520, i, s, fontsize=18, va="center", color=BODY)

    top = B + H + 0.014
    fig.text(0.548, top, "r", fontsize=18, fontweight="bold", color=HEAD)
    fig.text(0.548 + 0.440 * 0.300, top, "AUC", fontsize=18, fontweight="bold", color=HEAD)
    fig.text(0.548 + 0.440 * 0.515, top, "good rate (low → high)",
             fontsize=17, fontweight="bold", color=HEAD)

    # 标题拆两行，才能撑到接近 2 倍而不溢出画幅
    fig.text(0.030, 0.975, "Feature–Label Correlation Analysis",
             fontsize=38, fontweight="bold", va="top")
    fig.text(0.030, 0.936, "33 features × good/bad label",
             fontsize=38, fontweight="bold", va="top")
    fig.text(0.030, 0.898,
             "Point-biserial r (good = 1, bad = 0) · n = %s images · base good rate %.2f%%"
             % (format(n, ","), base * 100),
             fontsize=21, color=MUTED, va="top")

    notes = [
        "Teal = higher value → more likely GOOD · Red = higher value → more likely BAD · "
        "Gray (ns) = not significant (p ≥ 0.05).",
        "AUC = probability a good image ranks higher on the feature (0.5 = no discrimination).",
        "Good rate = % good images in the lowest vs highest bin of feature values (five-bin judgment).",
        "Note: clear_region_ratio and noise_texture_density show NO significant link —",
        "the strongest remaining signals come from tip-distortion and scan-noise families.",
    ]
    for i, line in enumerate(notes):
        fig.text(0.030, 0.088 - i * 0.0195, line, fontsize=15, color=MUTED)

    p = os.path.join(FIG_DIR, "feature_label_correlation_v2.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    print("saved", p)


# ---------------------------------------------------------------- 图 2
def fig_metal():
    material = [("Au", 4006, 69.4, "good 293/4006 (7.3%)", "#E0A32E"),
                ("Cu", 982, 17.0, "good 68/982 (6.9%)", "#C0504D"),
                ("Ag", 589, 10.2, "good 64/589 (10.9%)", "#8C99A8"),
                ("Graphite", 193, 3.3, "good 4/193 (2.1%)", "#2E6B4F")]
    surface = [("Au(111)", 4006, 69.4, None, "#E0A32E"),
               ("Cu(111)", 921, 16.0, None, "#C0504D"),
               ("Ag(111)", 589, 10.2, None, "#8C99A8"),
               ("Graphite", 193, 3.3, None, "#2E6B4F"),
               ("Cu(110)", 61, 1.1, None, "#C0504D")]

    fig = plt.figure(figsize=(11.0, 15.2))
    ax1 = fig.add_axes([0.270, 0.525, 0.695, 0.276])
    ax2 = fig.add_axes([0.270, 0.090, 0.695, 0.330])

    def panel(ax, items):
        n = len(items)
        for i, (name, v, pct, extra, c) in enumerate(items):
            ax.barh(i, v, height=0.52, color=c, edgecolor="none")
            ax.text(v + 120, i - (0.26 if extra else 0.0),
                    "%s · %.1f%%" % (format(v, ","), pct),
                    va="center", fontsize=44, color=BODY)
            if extra:
                ax.text(v + 120, i + 0.16, extra, va="center", fontsize=26, color=MUTED)
        ax.set_yticks(range(n))
        ax.set_yticklabels([it[0] for it in items], fontsize=46)
        ax.invert_yaxis()
        ax.set_xlim(0, 8800)
        ax.set_ylim(n - 0.42, -0.58)
        ax.set_xticks([0, 2000, 4000, 6000, 8000])
        ax.set_xticklabels(["0", "2000", "4000", "6000", "8000"], fontsize=34)
        ax.tick_params(axis="y", length=0, pad=16)
        ax.tick_params(axis="x", length=6, pad=12)
        ax.xaxis.grid(True, color=GRID, lw=1.2)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#8C9AA8")

    panel(ax1, material)
    panel(ax2, surface)
    ax1.set_title("By material", loc="left", fontsize=44, fontweight="bold", pad=16)
    ax2.set_title("By crystal surface", loc="left", fontsize=44, fontweight="bold", pad=16)

    fig.text(0.5, 0.972, "STM samples by substrate and surface",
             ha="center", va="top", fontsize=36, fontweight="bold")
    fig.text(0.5, 0.930, "5,770 classified · 5,823 annotated · 53 excluded",
             ha="center", va="top", fontsize=21, color=MUTED)

    fig.text(0.5, 0.012, "Graphite carries no metal-surface tag — it appears only in the upper panel.",
             ha="center", va="bottom", fontsize=18, color=MUTED)

    p = os.path.join(FIG_DIR, "metal_surface_bars_v2.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    print("saved", p)


# ---------------------------------------------------------------- 图 3
def fig_temperature():
    cats = [("LN2\n77 K", 5475, 94.9, "Good 418/5,475 (7.6%)", "#2E8B72"),
            ("LHe\n4 K", 35, 0.6, "Good 11/35 (31.4%)", "#6B5B95"),
            ("Room temp.\n~25 °C", 260, 4.5, "Good 0/260 (0.0%)", "#3E6FA3")]

    fig = plt.figure(figsize=(10.4, 7.2))
    ax = fig.add_axes([0.345, 0.175, 0.625, 0.585])

    for i, (name, v, pct, good, c) in enumerate(cats):
        ax.barh(i, v, height=0.46, color=c, edgecolor="none")
        inside = v > 2600
        x = v - 120 if inside else v + 120
        ha = "right" if inside else "left"
        col = "white" if inside else BODY
        col2 = "#E8F3EF" if inside else MUTED
        ax.text(x, i - 0.13, "%s · %.1f%%" % (format(v, ","), pct),
                ha=ha, va="center", fontsize=34, color=col)
        ax.text(x, i + 0.15, good, ha=ha, va="center", fontsize=20, color=col2)

    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels([c[0] for c in cats], fontsize=38, linespacing=1.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 9000)
    ax.set_ylim(len(cats) - 0.5, -0.6)
    ax.set_xticks([0, 2000, 4000, 6000, 8000])
    ax.set_xticklabels(["0", "2000", "4000", "6000", "8000"], fontsize=30)
    ax.set_xlabel("Classified images", fontsize=31, labelpad=14)
    ax.tick_params(axis="y", length=0, pad=16)
    ax.tick_params(axis="x", length=6, pad=10)
    ax.xaxis.grid(True, color=GRID, lw=1.2)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#8C9AA8")

    fig.text(0.5, 0.960, "STM scans by imaging temperature", ha="center", va="top",
             fontsize=40, fontweight="bold")
    fig.text(0.5, 0.872, "5,770 classified · 5,823 annotated · 53 excluded",
             ha="center", va="top", fontsize=21, color=MUTED)

    p = os.path.join(FIG_DIR, "temperature_bars_v2.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    print("saved", p)


if __name__ == "__main__":
    fig_correlation()
    fig_metal()
    fig_temperature()
