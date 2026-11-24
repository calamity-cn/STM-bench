# views/widgets/notion_records_dialog.py
"""实验记录查看对话框：展示当前图片日期前 3 天内（含当天）的操作记录。

数据由 utils/notion_records.py 从 Notion 导出 CSV 中检索而来。因为记录
与图片没有可靠的对照关系（当时记录不严格），这里只按**文件名日期**做
时间窗口匹配，把窗口内所有操作按时间顺序列出来，由人判断哪条相关。
"""
import html

from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QLabel, QTextBrowser,
                             QPushButton, QHBoxLayout)

#: 当天记录高亮色 / 前几天的普通色
_TODAY_STYLE = (
    'border-left:3px solid #1976D2; background:#E3F2FD; '
    'padding:6px 8px; margin:6px 0;'
)
_OTHER_STYLE = (
    'border-left:3px solid #BDBDBD; background:#FAFAFA; '
    'padding:6px 8px; margin:6px 0;'
)


def _esc(text) -> str:
    return html.escape(str(text or ''), quote=False).replace('\n', '<br>')


class NotionRecordsDialog(QDialog):
    """只读展示窗口：按时间升序列出窗口内的操作记录。"""

    def __init__(self, image_name, records, image_date=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle('实验记录 / Experiment records')
        self.resize(760, 620)

        layout = QVBoxLayout(self)
        layout.setSpacing(6)

        # ===== 标题：图片名 + 窗口范围 =====
        if image_date is not None:
            from datetime import timedelta
            start = image_date - timedelta(days=3)
            title = (f'{_esc(image_name)}<br>'
                     f'<span style="color:#666; font-size:12px;">'
                     f'窗口 {start:%Y-%m-%d} ~ {image_date:%Y-%m-%d}'
                     f'（当天 + 前 3 天），共 {len(records)} 条</span>')
        else:
            title = f'{_esc(image_name)}<br><span style="color:#666">文件名中没有日期，无法定位时间窗口</span>'
        title_label = QLabel(title)
        title_label.setWordWrap(True)
        title_label.setStyleSheet('font-weight: bold; font-size: 13px;')
        layout.addWidget(title_label)

        # ===== 记录正文 =====
        browser = QTextBrowser()
        browser.setOpenExternalLinks(False)
        browser.setStyleSheet('font-size: 13px;')
        browser.setHtml(self._build_html(records, image_date))
        layout.addWidget(browser, 1)

        # ===== 按钮 =====
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        close_btn = QPushButton('关闭 / Close')
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

    # ------------------------------------------------------------------
    @staticmethod
    def _build_html(records, image_date=None) -> str:
        if not records:
            return ('<div style="color:#888; padding:20px; text-align:center;">'
                    '该时间窗口内没有找到实验记录</div>')

        parts = []
        last_date = None
        for record in records:
            if record.date is None:
                continue
            if record.date != last_date:
                last_date = record.date
                parts.append(
                    f'<div style="font-weight:bold; color:#1976D2; '
                    f'margin:10px 0 2px 0;">📅 {record.date:%Y-%m-%d}</div>')

            is_today = (image_date is not None and record.dt is not None
                        and record.dt.date() == image_date)
            style = _TODAY_STYLE if is_today else _OTHER_STYLE

            title = record.work_title or record.task or '(无标题)'
            head = f'<b>{record.time_text or "--:--"}</b>  {_esc(title)}'
            if record.project:
                head += f'  <span style="color:#888;">[{_esc(record.project)}]</span>'

            lines = [head]
            if record.author:
                lines.append(
                    f'<span style="color:#555;">👤 {_esc(record.author)}</span>')
            if record.substrate:
                lines.append(
                    f'<span style="color:#555;">🧱 {_esc(record.substrate)}</span>')
            if record.details:
                lines.append(f'<div>{_esc(record.details)}</div>')
            if record.remarks:
                lines.append(
                    f'<div style="color:#777;">📝 {_esc(record.remarks)}</div>')

            parts.append(
                f'<div style="{style}">' + '<br>'.join(lines) + '</div>')

        parts.append(
            '<div style="color:#999; font-size:11px; margin-top:8px;">'
            '按 Notion 记录的日期时间排序；浅蓝底色为图片拍摄当天的操作。</div>')
        return ''.join(parts)
