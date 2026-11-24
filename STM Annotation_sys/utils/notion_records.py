# utils/notion_records.py
"""Notion 实验记录读取与按日期窗口检索。

数据来源：Notion 数据库「STM experimental record」按月导出的 CSV
（与程序目录同级，默认 `benchmark/notion csv`）。同一个月往往有普通版
和 `_all` 版两个导出（内容相同、仅排序不同），按行内容哈希去重即可。

已知的数据坑（都是实际踩到的）：
* 文件名里的月份不可信——出现过文件名叫 `2021-1` 里面全是 11 月数据的
  导出，所以一切以**行内 Date 字段**为准；
* Date 格式五花八门：`2023年1月2日`、`2023年1月2日 16:30 (GMT+8)`，
  改过的日期还会带箭头 `旧值 → 新值`——统一取**最后一个箭头右侧**的
  值作为生效日期；
* `Number` 列不是全局唯一键（同一个月的两个导出里同一个 Number 可能是
  两条不同记录），因此去重只按内容哈希，绝不能按 Number；
* `Project name` 是 Notion 的分组列，只有组内第一行有值，需要按文件内
  顺序向下填充。

查询口径：给定图片文件名 → 解析文件名开头的 YYYYMMDD 日期 → 返回
[日期-3天, 日期] 闭区间内的所有记录（扫描当天 + 之前三天）。
"""
import bisect
import csv
import hashlib
import os
import re
from datetime import datetime, timedelta

#: 文件名开头的 8 位日期，如 20230106-Au(111)_1_021a-001_Z.png
_FILENAME_DATE_RE = re.compile(r'(20\d{6})')

#: Notion Date 字段里的中文日期
_CN_DATE_RE = re.compile(r'(\d{4})年(\d{1,2})月(\d{1,2})日')
#: 同一段里的时刻（16:30 / 9:05）
_CN_TIME_RE = re.compile(r'(\d{1,2}):(\d{2})')


def date_from_filename(image_name: str):
    """从图片文件名解析拍摄日期（datetime.date）；解析不出返回 None。"""
    match = _FILENAME_DATE_RE.search(image_name or '')
    if not match:
        return None
    try:
        return datetime.strptime(match.group(1), '%Y%m%d').date()
    except ValueError:
        return None


def _effective_date_text(raw: str) -> str:
    """取 Date 字段里生效的一段：`旧值 → 新值` 取最后一个箭头右侧。"""
    return (raw or '').split('→')[-1].strip()


def parse_notion_date(raw: str):
    """解析 Notion 的中文日期字段，返回 datetime（无时刻则当天 00:00）。"""
    text = _effective_date_text(raw)
    date_match = _CN_DATE_RE.search(text)
    if not date_match:
        return None
    year, month, day = (int(g) for g in date_match.groups())
    hour, minute = 0, 0
    time_match = _CN_TIME_RE.search(text)
    if time_match:
        hour, minute = int(time_match.group(1)), int(time_match.group(2))
    try:
        return datetime(year, month, day, hour, minute)
    except ValueError:
        return None


class NotionRecord:
    """一条实验记录（一行 CSV）。"""

    __slots__ = ('number', 'project', 'task', 'work_title', 'author',
                 'substrate', 'details', 'remarks', 'files', 'dt',
                 'date_text', 'source_file')

    def __init__(self, **fields):
        for name in self.__slots__:
            setattr(self, name, fields.get(name))

    @property
    def date(self):
        return self.dt.date() if self.dt else None

    @property
    def time_text(self):
        return self.dt.strftime('%H:%M') if self.dt else ''

    def brief(self):
        """一行摘要（列表/状态栏用）。"""
        title = self.work_title or self.task or '(无标题)'
        return f'{self.dt:%Y-%m-%d %H:%M}  {title}' if self.dt else title


class NotionRecordStore:
    """全部实验记录的内存索引（懒加载，首次查询时才读 CSV）。"""

    def __init__(self, csv_dir: str):
        self.csv_dir = csv_dir
        self.records = []          # 按 (dt, number) 升序
        self._dts = []             # 与 records 对齐的日期列表，供 bisect
        self._loaded = False
        self.load_error = None

    # ------------------------------------------------------------------
    def _load(self):
        import glob
        import time

        started = time.time()
        csv_paths = sorted(glob.glob(os.path.join(self.csv_dir, '*.csv')))
        # digest -> (字段字典, 项目名列表)
        by_hash = {}
        for path in csv_paths:
            try:
                self._load_file(path, by_hash)
            except Exception as error:      # 单个文件损坏不拖垮整体
                print(f'[实验记录] 读取失败 {os.path.basename(path)}: {error}')

        records = []
        for fields, projects in by_hash.values():
            # 同一条操作被 Notion 分到多个组时会导出成多行（只有 Project
            # name 不同）——合并去重，项目名按出现顺序拼接
            unique_projects = list(dict.fromkeys(p for p in projects if p))
            fields['project'] = ' & '.join(unique_projects)
            records.append(NotionRecord(**fields))

        records.sort(key=lambda r: (r.dt or datetime.min, r.number or ''))
        self.records = records
        self._dts = [r.dt for r in records]
        self._loaded = True
        print(f'[实验记录] 已加载 {len(records)} 条（{len(csv_paths)} 个 CSV，'
              f'耗时 {time.time() - started:.1f}s）')

    def _load_file(self, path, by_hash):
        """读单个 CSV；组内向下填充 Project name，按内容哈希去重。

        哈希**不含** Project name（分组导出会让一条记录出现多行）和
        source_file（普通版/_all 版文件名不同），命中时合并项目名。
        """
        with open(path, 'r', encoding='utf-8-sig') as handle:
            reader = csv.DictReader(handle)
            project_carry = ''
            for row in reader:
                project = (row.get('Project name') or '').strip()
                if project:
                    project_carry = project
                date_raw = (row.get('Date') or '').strip()
                dt = parse_notion_date(date_raw)
                if dt is None:
                    continue            # 空行/汇总行没有日期，跳过

                fields = {
                    'number': (row.get('Number') or '').strip(),
                    'project': '',
                    'task': (row.get('Task') or '').strip(),
                    'work_title': (row.get('Work title') or '').strip(),
                    'author': (row.get('Author') or '').strip(),
                    'substrate': (row.get('substrate and overlayer') or '').strip(),
                    'details': (row.get('Experimental details') or '').strip(),
                    'remarks': (row.get('Remarks') or '').strip(),
                    'files': (row.get('Pictures/files') or '').strip(),
                    'dt': dt,
                    'date_text': date_raw,
                    'source_file': os.path.basename(path),
                }
                # 去重哈希不含 project / source_file / date_text：
                # project 会让分组记录重复，source_file 让普通版与 _all 版重复
                digest_fields = {k: v for k, v in fields.items()
                                 if k not in ('project', 'source_file')}
                digest = hashlib.md5(
                    '|'.join(str(digest_fields[k]) for k in sorted(digest_fields))
                    .encode('utf-8')
                ).hexdigest()
                entry = by_hash.setdefault(digest, (fields, []))
                entry[1].append(project or project_carry)

    # ------------------------------------------------------------------
    def _ensure_loaded(self):
        if not self._loaded:
            self._load()

    def records_in_window(self, image_name: str, days: int = 3):
        """图片日期往前 days 天（含当天）的记录，按时间升序。

        返回 (记录列表, 图片日期)。文件名没有日期时返回 ([], None)。
        """
        self._ensure_loaded()
        image_date = date_from_filename(image_name)
        if image_date is None or not self.records:
            return [], image_date

        window_start = datetime.combine(
            image_date - timedelta(days=days), datetime.min.time())
        window_end = datetime.combine(image_date, datetime.max.time())
        left = bisect.bisect_left(self._dts, window_start)
        right = bisect.bisect_right(self._dts, window_end)
        return self.records[left:right], image_date

    def count_in_window(self, image_name: str, days: int = 3) -> int:
        records, _date = self.records_in_window(image_name, days)
        return len(records)
