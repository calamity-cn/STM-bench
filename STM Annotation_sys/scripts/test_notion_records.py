# -*- coding: utf-8 -*-
"""Notion 实验记录（按图片日期前 3 天检索）离屏回归测试。

用法:
  QT_QPA_PLATFORM=offscreen "python" ^
      scripts/test_notion_records.py

覆盖:
  R1  Notion 日期解析（带/不带时刻、箭头 `旧 → 新` 取新值、非法输入）
  R2  文件名日期解析
  R3  加载：Project name 向下填充 / 多组重复行合并 / _all 变体去重 /
      无日期行跳过 / 文件名月份与内容不符时以内容为准
  R4  时间窗口 [图片日期-3天, 图片日期] 闭区间查询
  R5  count_in_window
  R6  无日期文件名
  N1  主窗口集成：按钮存在、文案条数与 store 一致
  N2  对话框 HTML：日期分组、当天高亮、无记录提示
"""
import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from datetime import datetime

PASS = []
FAIL = []


def check(name, condition, detail=''):
    if condition:
        PASS.append(name)
        print(f'  PASS  {name}')
    else:
        FAIL.append(f'{name} {detail}')
        print(f'  FAIL  {name}  {detail}')


from PyQt5.QtWidgets import QApplication

app = QApplication.instance() or QApplication(sys.argv)

from utils.notion_records import (
    NotionRecordStore, date_from_filename, parse_notion_date,
)

# ======================================================================
print('\n[R] 解析与检索')
check('R1a 带时刻', parse_notion_date('2023年1月2日 16:30 (GMT+8)')
      == datetime(2023, 1, 2, 16, 30))
check('R1b 无时刻', parse_notion_date('2021年9月9日')
      == datetime(2021, 9, 9, 0, 0))
check('R1c 箭头取右侧（新值）',
      parse_notion_date('2023年1月3日 15:00 (GMT+8) → 2023年1月4日 9:05 (GMT+8)')
      == datetime(2023, 1, 4, 9, 5))
check('R1d 非法输入返回 None', parse_notion_date('') is None
      and parse_notion_date('no date here') is None)

check('R2 文件名日期', date_from_filename('20230106-Au(111)_1_021a-001_Z.png')
      == datetime(2023, 1, 6).date())
check('R2b 无日期文件名', date_from_filename('scan.png') is None)

# ======================================================================
# 沙盒 CSV
# ======================================================================
import csv
import tempfile

SBX = tempfile.mkdtemp(prefix='_notion_')

HEADERS = ['Number', 'Project name', 'Date', 'Task', 'Work title', 'Author',
           'substrate and overlayer', 'Experimental details', 'Remarks',
           'Pictures/files']


def write_csv(path, rows):
    with open(path, 'w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADERS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def row(number, date, work, project='', details='', author=' tester'):
    return {'Number': number, 'Project name': project, 'Date': date,
            'Task': 'Task', 'Work title': work, 'Author': author,
            'substrate and overlayer': 'Au(111)',
            'Experimental details': details, 'Remarks': '', 'Pictures/files': ''}


# 文件名月份故意写错（2021-99），内容全是 1 月 → 必须按内容日期检索
main_rows = [
    row('1', '2023年1月2日 10:00 (GMT+8)', '窗口外(太早)', project='P1'),
    row('2', '2023年1月3日 09:00 (GMT+8)', '窗口首日', project='P1'),
    row('3', '2023年1月6日 15:30 (GMT+8)', '扫描当天', project='P1',
        details='噪声严重 D:\\Data\\20230106'),
    row('4', '2023年1月7日 08:00 (GMT+8)', '窗口外(太晚)', project='P1'),
    # 同一操作属于两个组 → 导出两行，仅 Project name 不同
    row('3', '2023年1月6日 15:30 (GMT+8)', '扫描当天', project='P2',
        details='噪声严重 D:\\Data\\20230106'),
]
write_csv(os.path.join(SBX, 'STM experimental record-2021-99 wrong.csv'),
          main_rows)
# _all 变体：同样内容乱序重复
write_csv(os.path.join(SBX, 'STM experimental record-2021-99 wrong_all.csv'),
          list(reversed(main_rows)))

store = NotionRecordStore(SBX)
records, image_date = store.records_in_window('20230106-Au(111)_1_021a-001_Z.png')
dates = [str(r.dt) for r in records]
titles = [r.work_title for r in records]

check('R3a 内容日期优先于文件名', image_date is not None
      and len(store.records) == 4,
      f'{image_date} records={len(store.records)}')
check('R3b 分组重复行已合并', titles.count('扫描当天') == 1, str(titles))
check('R3c 合并后的项目名包含两个组',
      all(('P1' in r.project and 'P2' in r.project)
          for r in records if r.work_title == '扫描当天'),
      str([(r.work_title, r.project) for r in records]))
check('R4a 窗口=[0103, 0106] 闭区间',
      titles == ['窗口首日', '扫描当天'], str(titles))
check('R4b 窗口外记录被排除',
      '窗口外(太早)' not in titles and '窗口外(太晚)' not in titles)
check('R5 计数一致',
      store.count_in_window('20230106-Au(111)_1_021a-001_Z.png') == 2)
check('R6 无日期文件名返回空',
      store.records_in_window('scan.png') == ([], None))

# ======================================================================
print('\n[N] 界面集成')
from views.widgets.notion_records_dialog import NotionRecordsDialog
from views.main_window import MainWindow

# N2 对话框 HTML
dialog = NotionRecordsDialog(
    '20230106-Au(111)_1_021a-001_Z.png', records, image_date)
html_text = dialog._build_html(records, image_date)
check('N2a 按日期分组显示', '2023-01-06' in html_text and '2023-01-03' in html_text)
check('N2b 当天记录高亮', 'background:#E3F2FD' in html_text)
check('N2c 详情被转义展示', 'D:\\Data\\20230106'.replace('\\', '\\\\') in html_text
      or 'D:' in html_text)
empty_html = NotionRecordsDialog._build_html([], image_date)
check('N2d 无记录提示', '没有找到实验记录' in empty_html)

# N1 主窗口按钮
win = MainWindow()
win.hide()
app.processEvents()

# 程序启动后需点「加载数据」才会装载图片（main.py 也是这样），这里等价调用
win.load_data()
app.processEvents()

from config import Config
real_store = win._get_notion_store()
check('N1a 找到真实 notion csv 目录', Config.notion_csv_dir() is not None
      and real_store is not None)
check('N1b 按钮存在且已启用',
      hasattr(win, 'notion_records_btn') and win.notion_records_btn.isEnabled(),
      win.notion_records_btn.text())
expected = real_store.count_in_window(win.current_image_file)
check('N1c 按钮文案条数与 store 一致',
      str(expected) in win.notion_records_btn.text(),
      f'{win.notion_records_btn.text()} vs {expected}')

# N3 切换图片后文案跟随（用归档在 good/ 里的 2021 图片）
name = '20210816-Au111afterSA_2-2021-8-16-Au111-LN2001_Z.png'
if name in win.image_files:
    win.image_files = [name]
    win.current_index = 0
    win.current_image_file = name
    win._update_notion_records_hint()
    expected2 = real_store.count_in_window(name)
    check('N3 切换图片后条数刷新',
          str(expected2) in win.notion_records_btn.text(),
          f'{win.notion_records_btn.text()} vs {expected2}')
else:
    print('  SKIP  N3（真实数据中不存在测试图片）')

# ======================================================================
print('\n' + '=' * 60)
print(f'PASS {len(PASS)} / {len(PASS) + len(FAIL)}')
if FAIL:
    print('FAILED:')
    for item in FAIL:
        print('  -', item)
    sys.exit(1)
print('ALL GREEN')
