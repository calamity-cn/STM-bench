"""
批量将文件夹内的 SXM 扫描文件转存为 PNG
=======================================
功能：
  - 读取指定文件夹内的所有 .sxm 文件（可选递归子文件夹）
  - 用 pySPM 读取指定通道（默认 'Current'）
    - Z 通道逐行扣除线性拟合展平；Current 通道保留原始值
  - 每个文件输出一张 PNG（按像素 percentiles 归一化上色）

依赖：pip install pySPM numpy matplotlib
用法：修改下方「用户可调参数」，然后运行  python save_pic.py
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')          # 无界面批量保存
import matplotlib.pyplot as plt
import pySPM
from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap


# ============================================================
#  自定义 colormap：复刻 Ag(111) 参考图「黑 -> 蔚蓝 -> 近白」配色
#  由参考图逐像素提取出的精确色带（24 个锚点），使输出颜色与参考图一致
# ============================================================
_STM_BLUE_ANCHORS = [
    (0.0000, '#000000'), (0.0435, '#000d1c'), (0.0870, '#001b38'),
    (0.1304, '#002854'), (0.1739, '#003570'), (0.2174, '#00428d'),
    (0.2609, '#0050aa'), (0.3043, '#005dc5'), (0.3478, '#006be1'),
    (0.3913, '#0078fe'), (0.4348, '#1182ff'), (0.4783, '#238bff'),
    (0.5217, '#3695ff'), (0.5652, '#479fff'), (0.6087, '#5aa9ff'),
    (0.6522, '#6cb2ff'), (0.6957, '#7ebbff'), (0.7391, '#90c5ff'),
    (0.7826, '#a3cfff'), (0.8261, '#b5d8ff'), (0.8696, '#c7e2ff'),
    (0.9130, '#d9ebff'), (0.9565, '#ebf5ff'), (1.0000, '#fdfeff'),
]
STM_BLUE = LinearSegmentedColormap.from_list('stm_blue', _STM_BLUE_ANCHORS, N=256)


# ============================================================
#  ★ 用户可调参数 ★ （根据实际情况自行修改）
# ============================================================

# --- 输入 / 输出文件夹 ---
_SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_DIR  = os.path.join(_SCRIPT_DIR, 'SXM')
OUTPUT_DIR = os.path.join(_SCRIPT_DIR, 'output', 'png')

# --- 是否递归处理子文件夹下的 .sxm ---
RECURSIVE = False

# --- 要输出的通道 ---
# 'Z' = 形貌图（自动做逐行线性拟合展平）
# 'Current' = 电流图（恒高模式，保留原始值，不做校正）
CHANNEL = 'Z'

# --- 电流取绝对值 ---
# True  = 对非 Z 通道取绝对值（不区分正负电流）
# False = 保留原始正负值
USE_ABS_CURRENT = False

# --- 输出 colormap ---
# 使用 STM_BLUE 蓝色渐变；如需其它可用 'gray' / 'bone' / 'afmhot' / 'inferno' / 'viridis'
CMAP = STM_BLUE

# --- 归一化方式（每个文件单独按其像素 percentiles 定 vmin/vmax）---
# 0/100 = 用该文件的最小/最大值，对比度最柔和（参考图用的就是这种方式）
# 若数据里有离群噪点，可设如 1 / 99 或 2 / 98 剔除两端的极端像素
LOW_PERCENTILE  = 1
HIGH_PERCENTILE = 99

# --- PNG 输出参数 ---
DPI       = 300
OVERWRITE = True        # False 时，已存在的同名 PNG 会被跳过

# --- 比例尺信息 ---
# 图片中不再绘制比例尺，所有图片的比例尺信息统一保存到这个 JSON 文件。
# 文件名会自动带年份后缀（从输出图片名的前 4 位推断）：
#   SCALE_INFO_JSON = 'scale_info.json'  ->  实际写 scale_info_2021.json
# 这样 2021、2022… 各年的索引不会互相覆盖。
# 若想固定写入某个名字（不推荐），把 YEAR_SUFFIX 设成具体年份即可。
SCALE_INFO_JSON = 'scale_info.json'
YEAR_SUFFIX = None      # None = 自动从图片名推断；否则用指定年份


def _resolve_year(scale_info, fallback_names=()):
    """确定索引文件该用哪个年份后缀。

    优先从已收集的条目键（图片文件名）里取年份众数；
    还没有条目时退回看输出目录里已有的图片名。
    一个都解析不到时返回 None（此时写成不带后缀的旧名字）。
    """
    import re as _re
    from collections import Counter as _Counter

    lead = _re.compile(r'^((?:19|20)\d{2})')

    def _count(names):
        c = _Counter()
        for n in names:
            m = lead.match(str(n))
            if m:
                c[m.group(1)] += 1
        return c

    counts = _count(scale_info.keys())
    if not counts:
        counts = _count(fallback_names)
    if not counts:
        return None
    # 次数优先，其次年份靠前，保证结果稳定
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _scale_info_filename(scale_info, out_dir):
    """拼出比例尺信息文件名（带年份后缀）。

    scale_info.json -> scale_info_2021.json
    推断不出年份时退回不带后缀的 SCALE_INFO_JSON。
    """
    stem, ext = os.path.splitext(SCALE_INFO_JSON)
    year = YEAR_SUFFIX
    if not year:
        try:
            existing = [p.name for p in out_dir.glob('*')
                        if p.is_file() and p.suffix.lower() in
                        ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')]
        except Exception:
            existing = []
        year = _resolve_year(scale_info, existing)
    if year:
        return f"{stem}_{year}{ext}"
    return SCALE_INFO_JSON



# ============================================================
#  SXM 文件读取与校正（逻辑与 stm_interactive_viewer.py 一致）
# ============================================================
def _to_float(value):
    """从 pySPM 头信息中的标量或字符串提取数值。"""
    if isinstance(value, (list, tuple, np.ndarray)):
        value = np.asarray(value).flatten()[0]
    text = str(value).replace(',', ' ').split()[0]
    return float(text)


def get_scan_width(filepath):
    """读取 SXM 的 X 扫描范围，返回以米为单位的宽度。"""
    scan = pySPM.SXM(os.path.abspath(filepath))
    header = scan.header
    for key in ('SCAN_RANGE', 'scan_range'):
        if key in header:
            values = header[key]
            if isinstance(values, str):
                values = values.replace(',', ' ').split()
            else:
                values = np.asarray(values).flatten()
            if len(values) >= 1:
                width = _to_float(values[0])
                if width > 0:
                    return width
    raise ValueError("SXM 头信息中没有有效的 SCAN_RANGE，无法写入比例尺信息")


def subtract_linear_fit(data):
    """对每一行（扫描线）分别做线性拟合并扣除，去除逐行的倾斜与偏移（subtract linear fit）。"""
    data = np.asarray(data, dtype=float)
    height, width = data.shape
    x = np.arange(width, dtype=float)
    design = np.column_stack((x, np.ones(width)))                  # [x, 1] 设计矩阵
    coeffs, _, _, _ = np.linalg.lstsq(design, data.T, rcond=None)  # 每行 slope/intercept -> (2, height)
    fitted = (design @ coeffs).T                                    # 每行拟合直线 -> (height, width)
    return data - fitted


def load_sxm_data(filepath, channel=CHANNEL, use_abs=USE_ABS_CURRENT):
    """读取单个 SXM 文件，返回校正后的像素矩阵 + 文件名、扫描宽度和命名标签。"""
    scan = pySPM.SXM(os.path.abspath(filepath))
    ch = scan.get_channel(channel)
    if ch is None:
        raise ValueError(f"未找到 '{channel}' 通道: {os.path.basename(filepath)}")

    # NaN 像素用有效值均值填充
    # 说明：某些扫描（探针未进隧道）整幅图都是 NaN，此时 nanmean 仍返回 NaN，
    # nan_to_num 填不进去 —— 这是**刻意保留的行为**：这类文件会渲染成纯黑占位图
    # （颜色数=1、RGB=0），用于让 png 与 sxm/csv 保持一一对应、不丢位。
    # 不要在这里判空报错，否则会破坏占位输出。
    if np.isnan(ch.pixels).any():
        finite_px = ch.pixels[np.isfinite(ch.pixels)]
        if finite_px.size:
            ch.pixels = np.nan_to_num(ch.pixels, nan=float(finite_px.mean()))
        # finite_px 为空 = 整幅无信号：保持 NaN 不动，交由绘图渲染成纯黑占位。
        # （原写法 nanmean 在空切片上是 no-op 但会刷 RuntimeWarning，这里显式跳过。）

    # Z 通道逐行扣除线性拟合；Current 通道保留原始值
    if channel.upper() == 'Z':
        data = subtract_linear_fit(ch.pixels)
    else:
        data = ch.pixels

    # 向下扫描时翻转行序，保证图像方向正确
    try:
        dir_key = 'SCAN_DIR' if 'SCAN_DIR' in scan.header else 'scan_dir'
        scan_dir = str(np.array(scan.header.get(dir_key, ['up'])).flatten()[0]).strip().lower()
    except Exception:
        scan_dir = 'unknown'
    if scan_dir == 'down':
        data = np.flipud(data)

    # 电流取绝对值（仅对非 Z 通道）
    abs_tag = ''
    if use_abs and channel.upper() != 'Z':
        data = np.abs(data)
        abs_tag = '_abs'

    scan_width = get_scan_width(filepath)
    return data, os.path.basename(filepath), abs_tag, scan_width


def get_scan_shape(filepath, fallback_shape=None):
    """尽量取扫描图真实尺寸，失败时返回 fallback（默认 256x256），用于黑色占位图。"""
    try:
        scan = pySPM.SXM(os.path.abspath(filepath))
        ch = scan.get_channel(CHANNEL)
        if ch is not None:
            shape = np.asarray(ch.pixels).shape
            if len(shape) == 2:
                return tuple(shape)
    except Exception:
        pass
    if fallback_shape is not None:
        return tuple(fallback_shape)
    return (256, 256)


# ============================================================
#  批量保存
# ============================================================
def main():
    in_dir = Path(INPUT_DIR)
    out_dir = Path(OUTPUT_DIR)

    if not in_dir.exists():
        print(f"输入文件夹不存在: {in_dir}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    # 收集 .sxm 文件
    pattern = '*.sxm'
    if RECURSIVE:
        files = sorted(in_dir.rglob(pattern))
    else:
        files = sorted(in_dir.glob(pattern))
    files = [f for f in files if f.is_file()]
    if not files:
        print(f"在 {in_dir} 中未找到任何 .sxm 文件")
        return

    print(f"找到 {len(files)} 个 .sxm 文件\n"
          f"  输入: {in_dir}\n"
          f"  输出: {out_dir}\n"
          f"  通道: {CHANNEL}{' |abs|' if USE_ABS_CURRENT and CHANNEL.upper() != 'Z' else ''}"
          f"   colormap: {CMAP}\n")

    n_ok, n_skip, failures = 0, 0, []
    scale_info = {}
    last_shape = None      # 最近一次成功图像的尺寸，失败时作为黑图兜底尺寸

    for fp in files:
        # 输出路径：递归时镜像输入目录结构，避免重名覆盖
        if RECURSIVE:
            file_out_dir = out_dir / fp.relative_to(in_dir).parent
        else:
            file_out_dir = out_dir
        file_out_dir.mkdir(parents=True, exist_ok=True)

        stem = fp.stem
        # 提前按与 load_sxm_data 相同的命名规则拼出输出路径，失败时也能据此写占位图
        abs_tag = '_abs' if (USE_ABS_CURRENT and CHANNEL.upper() != 'Z') else ''
        out_path = file_out_dir / f"{stem}_{CHANNEL}{abs_tag}.png"

        # 已存在且不覆盖：跳过（该位置已占用，不会错位）
        if out_path.exists() and not OVERWRITE:
            try:
                scan_width = get_scan_width(str(fp))
                image_shape = get_scan_shape(str(fp))
                relative_output = out_path.relative_to(out_dir).as_posix()
                scale_info[relative_output] = {
                    'source_file': str(fp.relative_to(in_dir).as_posix()),
                    'scan_width_m': scan_width,
                    'image_width_px': int(image_shape[1]),
                    'image_height_px': int(image_shape[0]),
                }
            except Exception as e:
                failures.append((fp.name, f'读取比例尺信息失败: {e}'))
            print(f"  跳过(已存在): {out_path.name}")
            n_skip += 1
            continue

        try:
            data, fname, _, scan_width = load_sxm_data(str(fp), CHANNEL, USE_ABS_CURRENT)

            # 归一化：每个文件按其像素 percentiles 定色标范围
            # 全 NaN 的空扫描：finite 为空 —— 这是**刻意保留的占位路径**，
            # 让它照常写出纯黑占位图（与原行为一致），不要跳过。
            finite = data[np.isfinite(data)]
            if finite.size == 0:
                print(f"  [PLACEHOLDER] {fname} 无有效像素 -> 输出纯黑占位图 "
                      f"{out_path.relative_to(out_dir)}")
                plt.imsave(out_path, data, cmap=CMAP, vmin=0, vmax=1,
                           origin='lower', format='png', dpi=DPI)
                relative_output = out_path.relative_to(out_dir).as_posix()
                scale_info[relative_output] = {
                    'source_file': str(fp.relative_to(in_dir).as_posix()),
                    'scan_width_m': scan_width,
                    'image_width_px': int(data.shape[1]),
                    'image_height_px': int(data.shape[0]),
                    'placeholder': True,          # 标记：无信号占位图
                }
                n_ok += 1
                continue

            vmin = np.percentile(finite, LOW_PERCENTILE)
            vmax = np.percentile(finite, HIGH_PERCENTILE)
            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
                vmax = vmin + 1e-9

            plt.imsave(out_path, data, cmap=CMAP, vmin=vmin, vmax=vmax,
                       origin='lower', format='png', dpi=DPI)
            last_shape = data.shape

            relative_output = out_path.relative_to(out_dir).as_posix()
            scale_info[relative_output] = {
                'source_file': str(fp.relative_to(in_dir).as_posix()),
                'scan_width_m': scan_width,
                'image_width_px': int(data.shape[1]),
                'image_height_px': int(data.shape[0]),
            }

            print(f"  [OK] {fname} [{CHANNEL}{abs_tag}] -> {out_path.relative_to(out_dir)}"
                  f"   range=[{finite.min():.4g}, {finite.max():.4g}]"
                  f"  vmin/vmax=[{vmin:.4g}, {vmax:.4g}]")
            n_ok += 1
        except Exception as e:
            failures.append((fp.name, str(e)))
            # 生成全黑占位图，保证输出文件与输入一一对应、后续操作不错位
            shape = get_scan_shape(str(fp), last_shape)
            plt.imsave(out_path, np.zeros((shape[0], shape[1], 3), dtype=np.uint8))
            try:
                scan_width = get_scan_width(str(fp))
                relative_output = out_path.relative_to(out_dir).as_posix()
                scale_info[relative_output] = {
                    'source_file': str(fp.relative_to(in_dir).as_posix()),
                    'scan_width_m': scan_width,
                    'image_width_px': int(shape[1]),
                    'image_height_px': int(shape[0]),
                }
            except Exception:
                pass
            print(f"  [FAIL] {fp.name}: {e}  -> 已写黑色占位图 {out_path.relative_to(out_dir)}")

    print("\n========== 完成 ==========")
    print(f"  成功: {n_ok}   跳过: {n_skip}   失败: {len(failures)}")
    if failures:
        print("  失败列表:")
        for name, err in failures:
            print(f"    - {name}: {err}")

    scale_info_path = out_dir / _scale_info_filename(scale_info, out_dir)
    with scale_info_path.open('w', encoding='utf-8') as json_file:
        json.dump(scale_info, json_file, ensure_ascii=False, indent=2)
    print(f"  比例尺信息: {scale_info_path}")


# ============================================================
#  程序入口
# ============================================================
if __name__ == "__main__":
    main()