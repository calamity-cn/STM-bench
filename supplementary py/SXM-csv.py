"""
批量把文件夹内 SXM 扫描文件的 Z 通道数据导出为 CSV
====================================================
功能：
  - 读取指定文件夹内的所有 .sxm 文件（可选递归子文件夹）
  - 用 pySPM 读取指定通道（默认 'Z' 形貌通道）
    - Z 通道可选逐行线性拟合展平（与 SXM-png.py 的 Z 通道处理一致）
  - 每个文件输出一个 CSV：
      FORMAT='matrix' -> 纯像素矩阵（行=扫描线，列=像素，无表头）
      FORMAT='long'   -> 长表 x,y,z（含物理坐标，便于 pandas 直接分析）
  - NORMALIZE=True 时，把每个文件的值线性归一化成 0~255 的整数（范围取法/截断可调），
    与 SXM-png.py 出图的色标范围一致（8 位 PNG 的可取值就是 0~255，共 256 级）；
    False 则输出原始物理数值（nm / m）
  - 所有文件的扫描范围 / 像素数 / 归一化映射范围 / Z 统计量统一写入一个 JSON
    （对齐 SXM-png.py 的 scale_info.json）

依赖：pip install pySPM numpy
用法：修改下方「用户可调参数」，然后运行  python SXM-csv.py
      也可以命令行覆盖默认输入/输出目录：
          python SXM-csv.py "输入文件夹" "输出文件夹"
"""

import json
import os
import sys
import numpy as np
import pySPM
from pathlib import Path


# ============================================================
#  ★ 用户可调参数 ★ （根据实际情况自行修改）
# ============================================================

# --- 输入 / 输出文件夹 ---
_SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_DIR  = os.path.join(_SCRIPT_DIR, 'SXM')
OUTPUT_DIR = os.path.join(_SCRIPT_DIR, 'output', 'csv')

# --- 是否递归处理子文件夹下的 .sxm ---
RECURSIVE = False

# --- 要导出的通道 ---
# 'Z'       = 形貌图高度（pySPM 读出即为米，真实高度）
# 'Current' = 电流图（恒高模式）
CHANNEL = 'Z'

# --- Z 通道逐行线性拟合展平 ---
# True  = 对每一行扫描线拟合直线并扣除，去掉逐行的倾斜/偏移（同 SXM-png.py 的 Z 通道）
# False = 导出原始高度值（不做任何校正）
FLATTEN = True

# --- NaN 像素处理（探针突变等造成的无效点）---
# True = 用该文件有效像素的均值填充；False = 保留 NaN（CSV 中写成空字段）
NAN_FILL = True

# --- 向下扫描时翻转行序（同 SXM-png.py，保证行序与 PNG 图像一致）---
FLIP_IF_DOWN = True

# --- 输出格式 ---
# 'matrix' = 纯数值矩阵，行=扫描线，列=像素点，无表头（最紧凑，pd.read_csv(header=None) 即可读）
# 'long'   = 长表，列为 x, y, z，含物理坐标（行数 = 像素总数，便于直接画图/拟合）
FORMAT = 'matrix'

# --- Z 数值单位 ---
# 'nm' = 纳米（默认，便于阅读；pySPM 原始值是米，这里 ×1e9）
# 'm'  = 米（pySPM 原始值，不做换算）
Z_UNIT = 'nm'

# --- 是否把 Z 减去该文件的有效像素均值（去掉整体高度偏置，只看起伏）---
ZERO_MEAN = False

# --- ★ 归一化：把每个值线性映射到 0~255 的整数 ★ ---
# True  = 每个文件单独按下面的方式定映射范围，输出 0~255 的整数（与 SXM-png.py 出图用的色标范围一致）
# False = 输出原始物理数值（nm 或 m）
NORMALIZE = True

# 映射区间：[NORM_MIN, NORM_MAX]。
# 必须是 0 ~ 255 —— 8 位图像/uint8 的可取值正好是 0~255 共 256 级，
# 取 256 会多出第 257 级、超出 uint8 范围（旧版曾用 256，已修正）。
NORM_MIN = 0
NORM_MAX = 255

# 映射范围的取法：
# 'percentile' = 用像素的 LOW/HIGH 百分位定范围（默认 1/99，剔除两端极端噪点，与出图一致）
# 'minmax'     = 用该文件的最小/最大值定范围
NORM_MODE = 'percentile'
NORM_LOW_PERCENTILE  = 1
NORM_HIGH_PERCENTILE = 99

# 超出范围的像素是否截断到 NORM_MIN / NORM_MAX（percentile 模式下建议保持 True）
NORM_CLAMP = True

# 输出整数（四舍五入）还是浮点
NORM_AS_INT = True

# --- 小数位数（仅在 NORMALIZE=False 或 NORM_AS_INT=False 时生效）；None = 全精度 ---
DECIMALS = 6

# --- CSV 分隔符 ---
DELIMITER = ','

# --- 覆盖已存在的同名 CSV；False 时跳过 ---
OVERWRITE = True

# --- 扫描范围等元信息统一保存到这个 JSON ---
# 文件名会自动带年份后缀（从本次处理的 SXM / csv 名前 4 位推断）：
#   METADATA_JSON = 'sxm_z_metadata.json'  ->  实际写 sxm_z_metadata_2021.json
# 这样 2021、2022… 各年的索引不会互相覆盖。
# 若想固定写入某个名字（不推荐），把 YEAR_SUFFIX 设成具体年份即可。
METADATA_JSON = 'sxm_z_metadata.json'
YEAR_SUFFIX = None      # None = 自动从文件名推断；否则用指定年份


def _resolve_year(metadata, source_files=()):
    """确定元数据文件该用哪个年份后缀。

    优先看已收集的条目键（csv 文件名），其次看本次处理的 SXM 文件名。
    取出现次数最多的年份；一个都解析不到时返回 None（写成不带后缀的旧名字）。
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

    counts = _count(metadata.keys())
    if not counts:
        counts = _count(source_files)
    if not counts:
        return None
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _metadata_filename(metadata, source_files=()):
    """拼出元数据文件名（带年份后缀）。

    sxm_z_metadata.json -> sxm_z_metadata_2021.json
    推断不出年份时退回不带后缀的 METADATA_JSON。
    """
    stem, ext = os.path.splitext(METADATA_JSON)
    year = YEAR_SUFFIX or _resolve_year(metadata, source_files)
    if year:
        return f"{stem}_{year}{ext}"
    return METADATA_JSON



# ============================================================
#  工具函数
# ============================================================
def _to_float(value):
    """从 pySPM 头信息中的标量或字符串提取数值。"""
    if isinstance(value, (list, tuple, np.ndarray)):
        value = np.asarray(value).flatten()[0]
    text = str(value).replace(',', ' ').split()[0]
    return float(text)


def _read_scan_range(scan):
    """从 SXM 头信息读取 X / Y 扫描范围，返回以米为单位的 (width, height)。"""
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
                height = _to_float(values[1]) if len(values) >= 2 else width
                if width > 0:
                    return width, height
    # 头信息里没有 SCAN_RANGE 时，退回用通道自身的 real size
    try:
        real = scan.get_channel(CHANNEL).size['real']
        width = float(real.get('x', 0.0))
        height = float(real.get('y', width))
        if width > 0:
            return width, height
    except Exception:
        pass
    raise ValueError("SXM 头信息中没有有效的 SCAN_RANGE，无法确定扫描范围")


def get_scan_range(filepath):
    """独立读取某个 SXM 的扫描范围（失败时抛异常）。"""
    return _read_scan_range(pySPM.SXM(os.path.abspath(filepath)))


def subtract_linear_fit(data):
    """对每一行（扫描线）分别做线性拟合并扣除，去除逐行的倾斜与偏移（subtract linear fit）。"""
    data = np.asarray(data, dtype=float)
    height, width = data.shape
    x = np.arange(width, dtype=float)
    design = np.column_stack((x, np.ones(width)))                  # [x, 1] 设计矩阵
    coeffs, _, _, _ = np.linalg.lstsq(design, data.T, rcond=None)  # 每行 slope/intercept -> (2, height)
    fitted = (design @ coeffs).T                                    # 每行拟合直线 -> (height, width)
    return data - fitted


def load_sxm_data(filepath, channel=CHANNEL, flatten=FLATTEN, nan_fill=NAN_FILL):
    """读取单个 SXM 文件，返回校正后的像素矩阵(米) + 文件名 + 扫描范围 + 扫描方向。"""
    scan = pySPM.SXM(os.path.abspath(filepath))
    ch = scan.get_channel(channel)
    if ch is None:
        raise ValueError(f"未找到 '{channel}' 通道: {os.path.basename(filepath)}")

    data = np.array(ch.pixels, dtype=float)

    # NaN 像素：默认用有效值均值填充
    if nan_fill and np.isnan(data).any():
        data = np.nan_to_num(data, nan=np.nanmean(data))

    # 逐行线性拟合展平
    if flatten:
        data = subtract_linear_fit(data)

    # 向下扫描时翻转行序，保证行序与 SXM-png.py 输出的图像一致
    try:
        dir_key = 'SCAN_DIR' if 'SCAN_DIR' in scan.header else 'scan_dir'
        scan_dir = str(np.array(scan.header.get(dir_key, ['up'])).flatten()[0]).strip().lower()
    except Exception:
        scan_dir = 'unknown'
    if FLIP_IF_DOWN and scan_dir == 'down':
        data = np.flipud(data)

    scan_width, scan_height = _read_scan_range(scan)
    return data, os.path.basename(filepath), scan_width, scan_height, scan_dir


def convert_z(data, unit=Z_UNIT, zero_mean=ZERO_MEAN):
    """把以米为单位的 Z 数据换算成目标单位，可选减去均值。"""
    data = np.asarray(data, dtype=float)
    factor = 1e9 if unit.lower() == 'nm' else 1.0
    out = data * factor
    if zero_mean and np.isfinite(out).any():
        out = out - np.nanmean(out)
    return out


def _fmt(decimals=DECIMALS):
    """np.savetxt 的格式串：None -> 全精度。"""
    return '%.10g' if decimals is None else f'%.{int(decimals)}f'


def normalize_data(data, norm_min=NORM_MIN, norm_max=NORM_MAX, mode=NORM_MODE,
                   low_pct=NORM_LOW_PERCENTILE, high_pct=NORM_HIGH_PERCENTILE,
                   clamp=NORM_CLAMP):
    """把数据线性映射到 [norm_min, norm_max]，返回 (映射后数据, 映射下限, 映射上限, 被截断的像素数)。

    mode='percentile' 时用像素百分位定范围（剔除两端极端值，与 SXM-png.py 出图一致）；
    mode='minmax' 时用最小/最大值定范围。
    """
    data = np.asarray(data, dtype=float)
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        raise ValueError("该文件没有有效像素，无法归一化")

    if str(mode).lower() == 'minmax':
        lo, hi = float(finite.min()), float(finite.max())
    else:
        lo = float(np.percentile(finite, low_pct))
        hi = float(np.percentile(finite, high_pct))
    if hi <= lo:                                  # 全平或只有一个值：避免除零
        hi = lo + 1e-12

    scale = (norm_max - norm_min) / (hi - lo)
    out = (data - lo) * scale + norm_min

    n_clip = 0
    if clamp:
        below = np.isfinite(out) & (out < norm_min)
        above = np.isfinite(out) & (out > norm_max)
        n_clip = int(below.sum() + above.sum())
        out = np.clip(out, norm_min, norm_max)
    return out, lo, hi, n_clip


def _write_array(out_path, arr, delimiter=DELIMITER, decimals=DECIMALS, as_int=False, header=None):
    """统一写表：as_int=True 写四舍五入后的整数（NaN 写成空字段），否则按 decimals 写浮点。"""
    arr = np.asarray(arr)
    kwargs = {'delimiter': delimiter}
    if header is not None:
        kwargs.update({'header': header, 'comments': ''})

    if as_int:
        # 四舍五入（半数远离零，而非 numpy 默认的银行家舍入）
        rounded = np.where(arr >= 0, np.floor(arr + 0.5), np.ceil(arr - 0.5))
        rounded = np.nan_to_num(rounded, nan=0.0)
        if np.isnan(arr).any():
            # 保留空字段，避免把无效点写成一个看起来像数据的 0
            text = np.where(np.isnan(arr), '', np.char.mod('%d', rounded))
            np.savetxt(str(out_path), text, fmt='%s', **kwargs)
        else:
            np.savetxt(str(out_path), rounded, fmt='%d', **kwargs)
    else:
        np.savetxt(str(out_path), arr, fmt=_fmt(decimals), **kwargs)


def save_csv_matrix(out_path, data, delimiter=DELIMITER, decimals=DECIMALS, as_int=False):
    """纯像素矩阵：直接写数值，无表头。"""
    _write_array(out_path, data, delimiter, decimals, as_int)


def save_csv_long(out_path, data, scan_width, scan_height, unit=Z_UNIT,
                  delimiter=DELIMITER, decimals=DECIMALS, as_int=False):
    """长表：列为 x,y,z（z 可能是归一化后的 0~255 整数），行数 = 像素总数。"""
    rows, cols = data.shape
    factor = 1e9 if unit.lower() == 'nm' else 1.0
    # 与 PNG 的 origin='lower' 一致：第 0 行在图像下方
    xs = np.linspace(0.0, scan_width * factor, cols)
    ys = np.linspace(0.0, scan_height * factor, rows)
    xx, yy = np.meshgrid(xs, ys)
    z_name = 'z_norm' if NORMALIZE else f'z_{unit.lower()}'
    table = np.column_stack((xx.ravel(), yy.ravel(), data.ravel()))
    header = f'x_{unit.lower()}{delimiter}y_{unit.lower()}{delimiter}{z_name}'
    _write_array(out_path, table, delimiter, decimals, as_int, header=header)


def save_csv_placeholder(out_path, shape, fmt=FORMAT, scan_width=0.0, scan_height=0.0,
                         unit=Z_UNIT, delimiter=DELIMITER, decimals=DECIMALS,
                         as_int=NORM_AS_INT and NORMALIZE):
    """写「无信号占位」csv：全 0。

    与 SXM-png.py 的纯黑占位图一一对应 —— 两者都代表「该次扫描没有有效信号」
    （探针未进隧道等），用零值占位是为了让 csv / png / sxm 三方数量与文件名
    始终严格对齐，下游按文件名匹配时不会缺位。

    形态与正常输出完全一致：
      - matrix：rows x cols 的全 0 矩阵，无表头
      - long  ：同样行数的 x,y,z 长表，z 全为 0
    这样下游读取代码不需要为占位做任何特殊分支。
    """
    rows, cols = int(shape[0]), int(shape[1])
    zeros = np.zeros((rows, cols), dtype=float)
    if str(fmt).lower() == 'long':
        save_csv_long(out_path, zeros, scan_width, scan_height, unit,
                      delimiter, decimals, as_int)
    else:
        save_csv_matrix(out_path, zeros, delimiter, decimals, as_int)
    return out_path


# ============================================================
#  批量导出
# ============================================================
def main():
    in_dir = Path(INPUT_DIR)
    out_dir = Path(OUTPUT_DIR)

    # 命令行可选覆盖：python SXM-csv.py 输入目录 输出目录
    if len(sys.argv) >= 2:
        in_dir = Path(sys.argv[1])
    if len(sys.argv) >= 3:
        out_dir = Path(sys.argv[2])

    if not in_dir.exists():
        print(f"输入文件夹不存在: {in_dir}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    # 收集 .sxm 文件（兼容大小写后缀）
    files = sorted({f for f in (in_dir.rglob('*') if RECURSIVE else in_dir.glob('*'))
                    if f.is_file() and f.suffix.lower() == '.sxm'})
    if not files:
        print(f"在 {in_dir} 中未找到任何 .sxm 文件")
        return

    print(f"找到 {len(files)} 个 .sxm 文件\n"
          f"  输入: {in_dir}\n"
          f"  输出: {out_dir}\n"
          f"  通道: {CHANNEL}   格式: {FORMAT}   单位: {Z_UNIT}"
          f"   展平: {FLATTEN}   去均值: {ZERO_MEAN}\n"
          + (f"  归一化: ON  -> [{NORM_MIN}, {NORM_MAX}]"
             f"  {'整数' if NORM_AS_INT else '浮点'}  范围取法: {NORM_MODE}"
             + (f" ({NORM_LOW_PERCENTILE}/{NORM_HIGH_PERCENTILE} 百分位)"
                if str(NORM_MODE).lower() != 'minmax' else '')
             + f"  截断: {NORM_CLAMP}\n"
             if NORMALIZE else "  归一化: OFF（输出原始物理数值）\n"))

    n_ok, n_skip, failures = 0, 0, []
    n_placeholder = 0          # 无信号占位（全 0）文件数，含在 n_ok 内
    metadata = {}
    source_names = []       # 本次处理的 SXM 文件名（年份推断的兜底依据）

    for fp in files:
        source_names.append(fp.name)
        # 输出路径：递归时镜像输入目录结构，避免重名覆盖
        file_out_dir = (out_dir / fp.relative_to(in_dir).parent) if RECURSIVE else out_dir
        file_out_dir.mkdir(parents=True, exist_ok=True)

        out_path = file_out_dir / f"{fp.stem}_{CHANNEL}.csv"
        rel_out = out_path.relative_to(out_dir).as_posix()

        # 已存在且不覆盖：跳过（仍登记元信息，保持记录完整）
        if out_path.exists() and not OVERWRITE:
            try:
                width, height = get_scan_range(str(fp))
                reshape = np.asarray(pySPM.SXM(os.path.abspath(str(fp))).get_channel(CHANNEL).pixels).shape
                metadata[rel_out] = {
                    'source_file': fp.relative_to(in_dir).as_posix(),
                    'channel': CHANNEL,
                    'unit': Z_UNIT,
                    'normalized': bool(NORMALIZE),
                    'scan_width_m': width,
                    'scan_height_m': height,
                    'image_width_px': int(reshape[1]),
                    'image_height_px': int(reshape[0]),
                }
            except Exception as e:
                failures.append((fp.name, f'读取元信息失败: {e}'))
            print(f"  跳过(已存在): {out_path.name}")
            n_skip += 1
            continue

        try:
            raw, fname, scan_width, scan_height, scan_dir = load_sxm_data(str(fp), CHANNEL, FLATTEN, NAN_FILL)
            data = convert_z(raw, Z_UNIT, ZERO_MEAN)

            # 归一化前的物理量统计（始终记录，便于回溯色标对应的真实高度）
            finite = data[np.isfinite(data)]
            if finite.size:
                z_min, z_max = float(finite.min()), float(finite.max())
                z_mean, z_std = float(finite.mean()), float(finite.std())
            else:
                z_min = z_max = z_mean = z_std = float('nan')

            norm_info = {}
            is_placeholder = False
            if NORMALIZE:
                if finite.size == 0:
                    # ── 无信号占位分支 ──────────────────────────────────
                    # 整幅图都是 NaN（探针未进隧道等空扫描）。这里**不报错、不跳过**，
                    # 而是写一张全 0 的 csv 占位，与 SXM-png.py 的纯黑占位图对应。
                    # 目的：让 csv / png / sxm 三方的数量与文件名严格对齐，
                    # 下游按文件名匹配时不会出现「有 png 没 csv」的缺位。
                    save_csv_placeholder(out_path, data.shape, FORMAT,
                                         scan_width, scan_height, Z_UNIT,
                                         DELIMITER, DECIMALS,
                                         NORM_AS_INT and NORMALIZE)
                    norm_info = {
                        'norm_min': NORM_MIN,
                        'norm_max': NORM_MAX,
                        'norm_mode': NORM_MODE,
                        'norm_low_value': 0.0,
                        'norm_high_value': 0.0,
                        'norm_clipped_px': 0,
                        'value_kind': 'int' if NORM_AS_INT else 'float',
                    }
                    n_placeholder += 1
                    is_placeholder = True
                    print(f"  [PLACEHOLDER] {fname} 无有效像素 -> 输出全 0 占位 {rel_out}"
                          f"  {data.shape[1]}x{data.shape[0]}")
                else:
                    data, norm_lo, norm_hi, n_clip = normalize_data(data)
                    norm_info = {
                        'norm_min': NORM_MIN,
                        'norm_max': NORM_MAX,
                        'norm_mode': NORM_MODE,
                        'norm_low_value': norm_lo,      # 映射下限对应的原始 Z（单位见 unit）
                        'norm_high_value': norm_hi,     # 映射上限对应的原始 Z
                        'norm_clipped_px': n_clip,
                        'value_kind': 'int' if NORM_AS_INT else 'float',
                    }

            if not NORMALIZE and finite.size == 0:
                # NORMALIZE=False 时的同款占位：不加这层会写出一个全 NaN 的 csv，
                # 下游拿到的是空字段矩阵，比全 0 更难处理。统一改成全 0 占位。
                save_csv_placeholder(out_path, data.shape, FORMAT,
                                     scan_width, scan_height, Z_UNIT,
                                     DELIMITER, DECIMALS, False)
                n_placeholder += 1
                is_placeholder = True
                print(f"  [PLACEHOLDER] {fname} 无有效像素 -> 输出全 0 占位 {rel_out}"
                      f"  {data.shape[1]}x{data.shape[0]}")

            if not is_placeholder:
                # 占位文件已在上面写好了，这里只处理正常数据
                if FORMAT.lower() == 'long':
                    save_csv_long(out_path, data, scan_width, scan_height, Z_UNIT,
                                  DELIMITER, DECIMALS, NORM_AS_INT and NORMALIZE)
                else:
                    save_csv_matrix(out_path, data, DELIMITER, DECIMALS, NORM_AS_INT and NORMALIZE)

            metadata[rel_out] = {
                'source_file': fp.relative_to(in_dir).as_posix(),
                'channel': CHANNEL,
                'unit': Z_UNIT,
                'flatten': bool(FLATTEN),
                'zero_mean': bool(ZERO_MEAN),
                'normalized': bool(NORMALIZE),
                'scan_dir': scan_dir,
                'scan_width_m': scan_width,
                'scan_height_m': scan_height,
                'image_width_px': int(data.shape[1]),
                'image_height_px': int(data.shape[0]),
                'z_min': z_min,
                'z_max': z_max,
                'z_mean': z_mean,
                'z_std': z_std,
                **norm_info,
            }

            if is_placeholder:
                # 占位文件：提示行已在上面打过，这里不再重复
                n_ok += 1
                continue

            range_txt = (f"[{NORM_MIN}, {NORM_MAX}] 映射自 [{norm_lo:.4g}, {norm_hi:.4g}] {Z_UNIT}"
                         if NORMALIZE else f"[{z_min:.4g}, {z_max:.4g}] {Z_UNIT}")
            print(f"  [OK] {fname} [{CHANNEL}] -> {rel_out}"
                  f"  {data.shape[1]}x{data.shape[0]}  {range_txt}")
            n_ok += 1
        except Exception as e:
            err = f"{type(e).__name__}: {e}".strip().rstrip(':')
            failures.append((fp.name, err))
            print(f"  [FAIL] {fp.name}: {err}")

    print("\n========== 完成 ==========")
    print(f"  成功: {n_ok}   跳过: {n_skip}   失败: {len(failures)}")
    if n_placeholder:
        print(f"  其中无信号占位(全 0): {n_placeholder}")
    if failures:
        print("  失败列表:")
        for name, err in failures:
            print(f"    - {name}: {err}")

    metadata_path = out_dir / _metadata_filename(metadata, source_names)
    with metadata_path.open('w', encoding='utf-8') as json_file:
        json.dump(metadata, json_file, ensure_ascii=False, indent=2)
    print(f"  元信息: {metadata_path}")


# ============================================================
#  程序入口
# ============================================================
if __name__ == "__main__":
    main()
