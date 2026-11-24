# utils/year_index.py
"""年份分片索引工具。

背景
----
同一类索引文件按年份分成多份：

    data/scale_info_2021.json
    data/scale_info_2022.json
    data/csv/sxm_z_metadata_2021.json
    data/csv/sxm_z_metadata_2022.json

上游 SXM-png.py / SXM-csv.py 每次导出都是**整表覆盖写**，所以如果没有
年份后缀，跑 2022 的数据会直接盖掉 2021 的索引。

本模块提供两侧都要用到的公共逻辑：

* :func:`detect_year_from_name`  —— 从图片 / SXM / csv 文件名解析年份
* :func:`merge_year_index_files`  —— 扫描全部分片并合并成一张表
* :func:`load_scale_info`        —— 合并加载 data/ 下全部 scale_info 分片
* :func:`load_sxm_metadata`      —— 合并加载 data/csv/ 下全部元数据分片

合并策略
--------
按**加载优先级从低到高**叠加：早期分片先写入，晚期分片覆盖同名键。
旧命名（不带年份，如 `scale_info.json`）优先级最低、最先加载，
因此一旦某键在带年份的分片里也存在，最终保留的是带年份的那份。

实测 2021（3469 条）与 2022（8428 条）的键完全无交集，
所以正常合并不会发生覆盖，上述规则只是兜底。
"""

import json
import os
import re
from typing import Dict, List, Optional, Tuple

from config import Config

#: 文件名开头的年份，如 '20210802-Au111...' -> '2021'
#: 只取**开头连续的 4 位**，后面的 `0802` 属于月日，不该被吃进来。
_LEADING_YEAR_RE = re.compile(r'^(?P<year>(19|20)\d{2})')

#: 索引条目里的 source_file 前缀年份（兜底用）
_SOURCE_YEAR_RE = re.compile(r'(?P<year>(19|20)\d{2})')


def detect_year_from_name(name: str) -> Optional[str]:
    """从文件名解析年份，解析不到返回 None。

    '20210802-Au111_afterSA-...-001_Z.png' -> '2021'
    'sxm_z_metadata_2022.json'             -> '2022'
    'scale_info.json'                      -> None
    'untitled.png'                         -> None

    只认文件名**开头**的 4 位年份，避免把 '...-2021-7-25-...' 这类
    文件名中段的日期误当成采样年份（开头那 8 位才是扫描起始日）。
    """
    if not name:
        return None
    base = os.path.basename(str(name))
    match = _LEADING_YEAR_RE.match(base)
    if match:
        return match.group('year')
    # 退一步：索引文件名里的下划线年份后缀
    return Config.parse_year_suffix(base)


def detect_year_from_source_file(source_file: str) -> Optional[str]:
    """从 source_file 字段解析年份（图片名解析失败时的兜底）。"""
    if not source_file:
        return None
    base = os.path.basename(str(source_file))
    match = _LEADING_YEAR_RE.match(base)
    if match:
        return match.group('year')
    match = _SOURCE_YEAR_RE.search(base)
    return match.group('year') if match else None


def infer_year_from_paths(paths) -> Optional[str]:
    """从一组文件路径里推断年份（取众数）。

    上游导出脚本用它决定索引文件该带哪个年份后缀。
    所有文件年份一致时直接返回；跨年时取出现最多的那一年；
    一个都解析不到时返回 None（此时调用方应退回不带后缀的旧命名）。
    """
    counts: Dict[str, int] = {}
    for path in paths or ():
        year = detect_year_from_name(path)
        if year:
            counts[year] = counts.get(year, 0) + 1
    if not counts:
        return None
    # 出现次数优先，其次年份靠前（保证结果稳定可复现）
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def load_index_file(path: str) -> Dict:
    """读单个索引 json，失败返回空 dict（不抛异常）。"""
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            data = json.load(handle)
    except Exception as error:  # noqa: BLE001 - 单份坏了不影响其他年份
        print('读取索引失败 %s: %s' % (path, error))
        return {}
    return data if isinstance(data, dict) else {}


def merge_year_index_files(paths) -> Tuple[Dict, List[Tuple[str, int]]]:
    """按顺序合并多份索引，返回 (合并结果, [(文件路径, 条数), ...])。

    后面的分片覆盖前面的同名键；调用方传入的顺序就是优先级顺序
    （Config.iter_* 已保证年份升序、旧命名最后）。
    """
    merged: Dict = {}
    report: List[Tuple[str, int]] = []
    for path in paths or ():
        data = load_index_file(path)
        report.append((path, len(data)))
        if data:
            merged.update(data)
    return merged, report


def load_scale_info() -> Tuple[Dict, List[Tuple[str, int]]]:
    """合并加载 data/ 下全部 scale_info 分片。"""
    return merge_year_index_files(Config.iter_scale_info_files())


def load_sxm_metadata() -> Tuple[Dict, List[Tuple[str, int]]]:
    """合并加载 data/csv/ 下全部 sxm_z_metadata 分片。"""
    return merge_year_index_files(Config.iter_sxm_metadata_files())


def split_by_year(mapping: Dict, key_field: str = 'source_file'
                  ) -> Dict[str, Dict]:
    """把一张大表按年份拆成 {年份: 子表}，供上游按年输出分片。

    年份优先取 key 前缀，其次取 value[key_field] 前缀；
    两者都取不到时归到 '未知'。
    """
    buckets: Dict[str, Dict] = {}
    for key, value in (mapping or {}).items():
        year = detect_year_from_name(key)
        if year is None and isinstance(value, dict):
            year = detect_year_from_source_file(value.get(key_field, ''))
        buckets.setdefault(year or '未知', {})[key] = value
    return buckets
