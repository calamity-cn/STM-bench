# views/widgets/auto_label_dialog.py
"""自动标注对话框：确认开始 → 模型预测 → 人工逐张复核。

流程（与旧版"半监督配置"不同）：
1. 弹出说明窗口，点击「确认开始」；
2. 程序用已有标注训练机器学习模型，然后预测所有未标注图片
   （此阶段不写入任何标注）；
3. 预测完成后弹出复核窗口：逐张显示图片和模型给出的标签；
4. 人工判定——标注正确 → 保存；需要修正 → 直接勾选/取消问题标签
   后保存（可添加或删除标签）；标注错误 → 删除标注，视为未标注。
"""
import os

from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QLabel, QSlider,
                             QGroupBox, QTextEdit, QProgressBar, QPushButton,
                             QHBoxLayout, QMessageBox, QFrame)
from PyQt5.QtCore import Qt, QThread, QObject, pyqtSignal, QTimer
from PyQt5.QtGui import QFont, QPixmap

from config import Config
from core.auto_labeler import AutoLabeler
from core.annotation_manager import AnnotationManager
from utils.data_loader import DataLoader


#: 复核窗口与主窗口共用的中英文文案（与主窗口 _tr 的键保持一致）
REVIEW_TEXTS = {
    '使用上次坏图片选项': 'Use Previous Bad Image Options',
    '把上次提交的坏图片问题一键套用到当前图片':
        'Apply the previous bad-image problems to this image',
    '暂无上次坏图片选项': 'No previous bad-image options available',
    '已套用上次坏图片选项': 'Applied previous bad-image options',
    '一键通过剩余全部自动标注': 'Pass All Remaining Auto Labels',
    '把剩余未复核的自动标注全部按模型预测保存（会先要求确认）':
        'Save all remaining un-reviewed auto labels as predicted '
        '(confirmation required)',
    '没有待复核的自动标注了': 'No auto labels left to review',
    '已取消一键通过': 'Pass-all cancelled',
}


def _tr(text):
    """把中文文案按当前界面语言翻译（auto_label_dialog 内使用）"""
    try:
        from views.main_window import get_ui_language
        lang = get_ui_language()
    except Exception:  # noqa: BLE001
        lang = 'zh'
    if lang == 'en':
        return REVIEW_TEXTS.get(text, text)
    return text


class AutoLabelWorker(QObject):
    """后台线程 worker：训练模型并预测未标注图片（全程不写盘）。

    在工作线程里运行 collect_predictions，通过 progress 信号汇报
    逐张进度（done, total, image_name），结束时用 finished 信号把
    结果列表整体发回主窗口线程。
    """

    progress = pyqtSignal(int, int, str)
    finished = pyqtSignal(object)

    def __init__(self, confidence_threshold):
        super().__init__()
        self.confidence_threshold = confidence_threshold

    def run(self):
        try:
            labeler = AutoLabeler()
            results = labeler.collect_predictions(
                self.confidence_threshold,
                progress_callback=lambda done, total, name:
                    self.progress.emit(done, total, name))
        except Exception as error:  # noqa: BLE001
            # 任何异常都不允许杀死线程：转成 train_failed 结果回主线程提示
            import traceback
            traceback.print_exc()
            results = [{'status': 'train_failed',
                        'message': f'{type(error).__name__}: {error}',
                        'image': None, 'prediction': None,
                        'confidence': 0.0, 'label': None,
                        'bad_categories': []}]
        self.finished.emit(results)


class AutoLabelDialog(QDialog):
    """自动标注配置 + 执行窗口（确认后开始训练与预测）"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.results = []          # 预测结果，复核窗口使用
        self.auto_labeler = None   # worker 中的实例（仅统计显示用）
        self.initUI()

    def initUI(self):
        self.setWindowTitle('自动标注 - 机器学习预测 + 人工复核')
        self.setMinimumSize(560, 520)
        self.setModal(True)

        layout = QVBoxLayout()

        title = QLabel('机器学习自动标注')
        title.setFont(QFont('Arial', 16, QFont.Bold))
        layout.addWidget(title)

        info = QLabel(
            '流程说明：\n'
            '① 点击「确认开始」后，程序用你已标注的图片训练机器学习模型；\n'
            '② 模型逐张预测所有未标注图片的类别（此阶段不写入标注）；\n'
            '③ 预测完成后进入复核窗口：逐张显示图片和模型给出的标签；\n'
            '④ 你来判定——标注正确直接保存；需要修正可直接勾选/取消'
            '问题标签后保存（添加或删除标签都行）；标注错误则删除标注，'
            '视为未被标注过的图片。'
        )
        info.setWordWrap(True)
        info.setStyleSheet('background-color: #f0f0f0; padding: 10px; '
                           'line-height: 1.5;')
        layout.addWidget(info)

        form_layout = QVBoxLayout()

        confidence_row = QHBoxLayout()
        self.confidence_slider = QSlider(Qt.Horizontal)
        self.confidence_slider.setRange(50, 95)
        self.confidence_slider.setValue(
            int(Config.DEFAULT_CONFIDENCE_THRESHOLD * 100))
        self.confidence_slider.setTickInterval(5)
        self.confidence_slider.setTickPosition(QSlider.TicksBelow)
        self.confidence_label = QLabel(
            f'{Config.DEFAULT_CONFIDENCE_THRESHOLD * 100:.0f}%')
        confidence_row.addWidget(self.confidence_slider)
        confidence_row.addWidget(self.confidence_label)
        form_layout.addWidget(QLabel('置信度阈值（低于该置信度的预测归为「不确定」）:'))
        form_layout.addLayout(confidence_row)
        layout.addLayout(form_layout)

        self.stats_group = QGroupBox('当前状态')
        stats_layout = QVBoxLayout()
        self.stats_text = QTextEdit()
        self.stats_text.setReadOnly(True)
        self.stats_text.setMaximumHeight(100)
        stats_layout.addWidget(self.stats_text)
        self.stats_group.setLayout(stats_layout)
        layout.addWidget(self.stats_group)

        self.progress_label = QLabel('')
        self.progress_label.setVisible(False)
        layout.addWidget(self.progress_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        button_layout = QHBoxLayout()
        self.start_btn = QPushButton('✅ 确认开始')
        self.start_btn.setStyleSheet(
            'background-color: #4CAF50; color: white; padding: 10px; '
            'font-size: 14px; font-weight: bold;')
        self.start_btn.clicked.connect(self.start_auto_labeling)

        self.cancel_btn = QPushButton('取消')
        self.cancel_btn.clicked.connect(self.reject)

        button_layout.addWidget(self.start_btn)
        button_layout.addWidget(self.cancel_btn)
        layout.addLayout(button_layout)

        self.setLayout(layout)

        self.confidence_slider.valueChanged.connect(self.update_confidence_label)
        self.update_stats()

    def update_confidence_label(self, value):
        self.confidence_label.setText(f'{value}%')

    def _summary(self):
        if self.auto_labeler is None:
            self.auto_labeler = AutoLabeler()
        return self.auto_labeler.get_summary()

    def update_stats(self):
        """更新统计信息"""
        try:
            summary = self._summary()
        except Exception as error:  # noqa: BLE001
            self.stats_text.setText(f'统计读取失败: {error}')
            return
        stats_text = (
            f"图库总图片数: {summary['total_images']}\n"
            f"已标注: {summary['annotated']}\n"
            f"未标注（将被自动预测）: {summary['remaining']}"
        )
        self.stats_text.setText(stats_text)

    def start_auto_labeling(self):
        """确认后开始：训练模型 → 预测未标注图片"""
        summary = self._summary()
        if summary['annotated'] < Config.MIN_TRAINING_SAMPLES:
            QMessageBox.warning(
                self, '标注样本不足',
                f'当前已标注 {summary["annotated"]} 张，'
                f'至少需要 {Config.MIN_TRAINING_SAMPLES} 张才能训练模型。\n'
                f'请先手动标注更多图片。')
            return
        if summary['remaining'] <= 0:
            QMessageBox.information(
                self, '提示', '所有图片都已标注完成，无需自动标注。')
            return

        confidence = self.confidence_slider.value() / 100.0
        reply = QMessageBox.question(
            self, '确认开始自动标注',
            f'即将用现有 {summary["annotated"]} 张标注训练机器学习模型，\n'
            f'然后预测 {summary["remaining"]} 张未标注图片。\n\n'
            f'预测结果不会直接保存——稍后会弹出复核窗口，\n'
            f'由你逐张确认：可保存、可勾选/取消问题标签后保存、\n'
            f'也可删除标注视为未标注。\n\n'
            f'确认开始？',
            QMessageBox.Yes | QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, summary['remaining'])
        self.progress_label.setVisible(True)
        self.progress_label.setText('正在训练模型...')

        self.thread = QThread()
        self.worker = AutoLabelWorker(confidence)
        self.worker.moveToThread(self.thread)

        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.on_progress)
        self.worker.finished.connect(self.on_finished)
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)

        self.thread.start()

    def on_progress(self, done, total, image_name):
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(done)
        short = image_name if len(image_name) <= 48 else '...' + image_name[-45:]
        self.progress_label.setText(f'预测中 {done}/{total}: {short}')

    def on_finished(self, results):
        """预测完成 → 保存结果并关闭，由主窗口打开复核窗口"""
        self.progress_bar.setVisible(False)
        self.progress_label.setVisible(False)
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(True)

        if results and results[0].get('status') == 'train_failed':
            QMessageBox.warning(
                self, '训练失败',
                f'模型训练失败，未进行任何自动标注。\n\n{results[0].get("message", "")}')
            return

        success_count = sum(1 for r in results if r.get('status') == 'success')
        failed_count = len(results) - success_count
        if success_count == 0:
            QMessageBox.warning(
                self, '没有预测结果',
                f'没有图片被成功预测（失败 {failed_count} 张），\n'
                f'请检查模型是否已训练、图片与 JSON 是否匹配。')
            return

        self.results = results
        self.accept()


class AutoLabelReviewDialog(QDialog):
    """人工复核窗口：逐张显示图片和自动标注的标签。

    可直接保存；也可在下方勾选/取消问题标签修正后保存（添加或删除
    标签均可）；或删除标注，该图片视为未被标注过。未复核到的预测
    一律不保存。
    """

    def __init__(self, results, parent=None):
        super().__init__(parent)
        self.results = [r for r in results if r.get('status') == 'success']
        self.failed_results = [r for r in results if r.get('status') != 'success']
        self.index = 0
        self.saved_count = 0
        self.deleted_count = 0
        # 独立实例：写盘路径一致；主窗口在复核结束后会自行刷新
        self.annotation_manager = AnnotationManager()
        self.data_loader = DataLoader()
        self.initUI()
        if self.results:
            self.show_current()
        else:
            QTimer.singleShot(0, self.finish_review)

    def initUI(self):
        self.setWindowTitle('自动标注复核 - 请逐张确认')
        self.setMinimumSize(680, 720)
        self.setModal(True)

        layout = QVBoxLayout()

        self.progress_label = QLabel('')
        self.progress_label.setAlignment(Qt.AlignCenter)
        self.progress_label.setStyleSheet('font-size: 14px; color: #555;')
        layout.addWidget(self.progress_label)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(640, 420)
        self.image_label.setStyleSheet(
            'background-color: #FAFAFA; border: 1px solid #DDD;')
        layout.addWidget(self.image_label)

        self.name_label = QLabel('')
        self.name_label.setAlignment(Qt.AlignCenter)
        self.name_label.setStyleSheet('color: #777; font-size: 12px;')
        layout.addWidget(self.name_label)

        self.pred_label = QLabel('')
        self.pred_label.setAlignment(Qt.AlignCenter)
        self.pred_label.setStyleSheet('font-size: 16px; font-weight: bold;')
        layout.addWidget(self.pred_label)

        # ---- 标签编辑区：勾选 = 添加该问题标签，取消 = 删除该标签 ----
        self.tag_group = QGroupBox('问题标签（可自由增删，多选即组合标签）')
        tag_layout = QHBoxLayout()
        self.tag_buttons = {}
        for zh_name, _en in Config.BAD_IMAGE_CATEGORIES:
            btn = QPushButton(zh_name)
            btn.setCheckable(True)
            btn.setStyleSheet(
                'QPushButton { padding: 6px 10px; }'
                'QPushButton:checked { background-color: #C62828; '
                'color: white; font-weight: bold; }')
            btn.toggled.connect(self.update_save_preview)
            self.tag_buttons[zh_name] = btn
            tag_layout.addWidget(btn)
        tag_layout.addStretch(1)
        self.tag_group.setLayout(tag_layout)
        layout.addWidget(self.tag_group)

        # 「使用上次坏图片选项」：与主窗口按钮同功能——把上次提交的
        # 坏图片问题一键套用到当前图片的勾选状态上。
        self.copy_bad_categories_btn = QPushButton(
            '📋 ' + _tr('使用上次坏图片选项'))
        self.copy_bad_categories_btn.setToolTip(
            _tr('把上次提交的坏图片问题一键套用到当前图片'))
        self.copy_bad_categories_btn.setStyleSheet(
            'background-color: #795548; color: white; padding: 8px; '
            'font-size: 13px; border-radius: 3px; font-weight: bold;')
        self.copy_bad_categories_btn.clicked.connect(
            self.apply_last_bad_categories)
        layout.addWidget(self.copy_bad_categories_btn)

        self.save_preview = QLabel('')
        self.save_preview.setAlignment(Qt.AlignCenter)
        self.save_preview.setWordWrap(True)
        self.save_preview.setStyleSheet(
            'color: #1565C0; font-size: 13px; font-weight: bold; padding: 2px;')
        layout.addWidget(self.save_preview)

        self.hint_text_default = ('确认保存、修改标签后保存，或删除标注视为未标注。  '
                                  '（快捷键：Y = 保存标注，N = 删除标注；'
                                  '关闭窗口则未复核的预测全部作废）')
        self.hint_label = QLabel(self.hint_text_default)
        self.hint_label.setAlignment(Qt.AlignCenter)
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet('color: #555; font-size: 12px; padding: 4px;')
        layout.addWidget(self.hint_label)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet('color: #DDD;')
        layout.addWidget(line)

        button_layout = QHBoxLayout()
        self.save_btn = QPushButton('💾 保存标注（Y）')
        self.save_btn.setStyleSheet(
            'background-color: #4CAF50; color: white; padding: 12px; '
            'font-size: 15px; font-weight: bold;')
        self.save_btn.setShortcut('Y')
        self.save_btn.clicked.connect(self.on_save)

        self.delete_btn = QPushButton('🗑 删除标注，视为未标注（N）')
        self.delete_btn.setStyleSheet(
            'background-color: #E53935; color: white; padding: 12px; '
            'font-size: 15px; font-weight: bold;')
        self.delete_btn.setShortcut('N')
        self.delete_btn.clicked.connect(self.on_delete)

        button_layout.addWidget(self.save_btn)
        button_layout.addWidget(self.delete_btn)
        layout.addLayout(button_layout)

        # 一键通过：把剩余所有自动标注原样保存（需二次确认）
        self.pass_all_btn = QPushButton(
            '✅✅ ' + _tr('一键通过剩余全部自动标注'))
        self.pass_all_btn.setToolTip(
            _tr('把剩余未复核的自动标注全部按模型预测保存（会先要求确认）'))
        self.pass_all_btn.setStyleSheet(
            'background-color: #0277BD; color: white; padding: 12px; '
            'font-size: 15px; font-weight: bold;')
        self.pass_all_btn.clicked.connect(self.on_pass_all)
        layout.addWidget(self.pass_all_btn)

        self.setLayout(layout)

    # ------------------------------------------------------------------
    def show_current(self):
        result = self.results[self.index]
        total = len(self.results)
        self.progress_label.setText(f'第 {self.index + 1} / {total} 张')

        image_name = result.get('image', '')
        self.name_label.setText(f'📄 {image_name}')

        label = result.get('label') or '未知'
        confidence = result.get('confidence', 0.0)
        cats = result.get('bad_categories') or []
        detail = f'{label}（{"、".join(cats)}）' if cats else label
        self.pred_label.setText(
            f'🤖 模型自动标注: {detail}   置信度 {confidence * 100:.0f}%')

        if label == '好图片':
            color = '#2E7D32'
        elif label == '不确定':
            color = '#E65100'
        else:
            color = '#C62828'
        self.pred_label.setStyleSheet(
            f'font-size: 16px; font-weight: bold; color: {color};')

        # 按模型预测预勾选问题标签（blockSignals 避免误触发预览刷新）
        predicted_cats = set(cats)
        for zh_name, btn in self.tag_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(zh_name in predicted_cats)
            btn.blockSignals(False)

        self.image_label.setText('加载图片中...')
        pixmap = None
        path = self.data_loader.find_image_path(image_name)
        if path and os.path.isfile(path):
            pixmap = QPixmap(path)
        if pixmap is not None and not pixmap.isNull():
            scaled = pixmap.scaled(
                self.image_label.width(), self.image_label.height(),
                Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.image_label.setPixmap(scaled)
        else:
            self.image_label.setText('（该格式无法预览，请依据文件名与标签判断）')

        self.hint_label.setText(self.hint_text_default)
        self.update_save_preview()

    # ------------------------------------------------------------------
    def current_cats(self):
        """当前勾选的问题标签（按 BAD_IMAGE_CATEGORIES 登记顺序）"""
        return [zh_name for zh_name, _en in Config.BAD_IMAGE_CATEGORIES
                if self.tag_buttons[zh_name].isChecked()]

    def _last_bad_categories(self):
        """上次提交的坏图片问题（存在主窗口上，供跨窗口共享）"""
        parent = self.parent()
        if parent is None:
            return []
        return list(getattr(parent, 'last_bad_categories', None) or [])

    def _remember_bad_categories(self, cats):
        """把本次保存的问题标签记到主窗口，供「使用上次坏图片选项」复用"""
        parent = self.parent()
        if parent is not None and hasattr(parent, 'last_bad_categories'):
            parent.last_bad_categories = list(cats)

    def apply_last_bad_categories(self):
        """一键套用上次提交的坏图片问题到当前图片的勾选状态。"""
        last_categories = self._last_bad_categories()
        if not last_categories:
            QMessageBox.information(
                self, '提示 / Hint', _tr('暂无上次坏图片选项'))
            return
        last_set = set(last_categories)
        for zh_name, btn in self.tag_buttons.items():
            btn.setChecked(zh_name in last_set)
        self.update_save_preview()
        self.statusBar_hint(
            f'{_tr("已套用上次坏图片选项")}: {"+".join(self.current_cats())}')

    def statusBar_hint(self, text):
        """在复核窗口底部提示区显示一行反馈（没有状态栏时降级为打印）"""
        if hasattr(self, 'hint_label') and self.hint_label is not None:
            self.hint_label.setText(text)
        return

    def update_save_preview(self):
        """显示点「保存」后会写入的标签预览"""
        result = self.results[self.index]
        cats = self.current_cats()
        if cats:
            text = f'将保存为: 问题图片（{"+".join(cats)}）'
        elif (result.get('label') or '') in ('好图片', '不确定'):
            text = f'将保存为: {result["label"]}'
        else:
            text = '⚠ 未勾选任何问题标签——点「保存」会询问保存成什么'
        self.save_preview.setText(text)

    def on_save(self):
        """保存当前标注：按勾选的问题标签保存（可添加或删除标签）"""
        result = self.results[self.index]
        cats = self.current_cats()
        if cats:
            # 主标签取登记顺序里的第一个问题，bad_categories 存全部
            label = cats[0]
        elif (result.get('label') or '') in ('好图片', '不确定'):
            label = result['label']
        else:
            # 坏图预测但标签被清空：询问保存成什么；取消则留在本张
            label = self._resolve_empty_save(result)
            if label is None:
                return
        if self._save_one(result, label, cats):
            self.next_image()

    def _save_one(self, result, label, cats):
        """保存单张标注（不含前进/弹窗），成功返回 True。

        失败会弹错误提示并返回 False，由调用方决定是否继续。
        """
        try:
            self.annotation_manager.save_annotation(result['image'], label, cats)
            self.saved_count += 1
        except Exception as error:  # noqa: BLE001
            QMessageBox.warning(self, '保存失败',
                                f'{result.get("image")}: {error}')
            return False
        # 记住本次的问题标签，供「使用上次坏图片选项」复用（与主窗口口径一致）
        if cats:
            self._remember_bad_categories(cats)
        return True

    def on_pass_all(self):
        """一键通过：把剩余（含当前张）未复核的自动标注原样保存。

        保存的是模型预测结果本身——即当前张按界面上的勾选状态，其余
        按各自的预测标签；需要用户**二次确认**后才会执行。
        """
        remaining = self.results[self.index:]
        pending = len(remaining)
        if pending <= 0:
            QMessageBox.information(self, '提示 / Hint',
                                    _tr('没有待复核的自动标注了'))
            return

        # 统计一下即将保存的构成，便于用户确认
        good = sum(1 for r in remaining
                   if (r.get('label') or '') == '好图片')
        uncertain = sum(1 for r in remaining
                        if (r.get('label') or '') == '不确定')
        bad = pending - good - uncertain

        # ---- 二次确认（第一次：说明后果）----
        first = QMessageBox.question(
            self, '一键通过全部自动标注',
            f'将把剩余 {pending} 张未复核图片**全部按模型预测直接保存**，'
            f'不再逐张确认：\n\n'
            f'  • 好图片: {good} 张\n'
            f'  • 不确定: {uncertain} 张\n'
            f'  • 问题图片: {bad} 张\n\n'
            f'其中当前这张会按你现在的标签勾选状态保存。\n'
            f'确定要全部通过吗？',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if first != QMessageBox.Yes:
            self.statusBar_hint(_tr('已取消一键通过'))
            return

        # ---- 二次确认（第二次：最终确认，防误点）----
        second = QMessageBox.question(
            self, '再次确认',
            f'确认无误？确认后将立即保存上述 {pending} 张图片的标注，'
            f'此操作不会逐张展示，\n保存后可在主界面逐张检查、修改或删除标注。\n\n'
            f'真的要一键通过吗？',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if second != QMessageBox.Yes:
            self.statusBar_hint(_tr('已取消一键通过'))
            return

        # ---- 执行：当前张用界面勾选状态，其余用各自预测 ----
        cur = self.results[self.index]
        cur_cats = self.current_cats()
        if cur_cats:
            cur_label = cur_cats[0]
        elif (cur.get('label') or '') in ('好图片', '不确定'):
            cur_label = cur['label']
        else:
            # 当前张标签被清空且不是好/不确定：这一张跳过保存，留待人工处理
            cur_label = None

        saved = failed = skipped = 0
        if cur_label is not None:
            if self._save_one(cur, cur_label, cur_cats):
                saved += 1
            else:
                failed += 1
        else:
            skipped += 1

        for result in self.results[self.index + 1:]:
            label = result.get('label')
            cats = list(result.get('bad_categories') or [])
            if not label:
                skipped += 1
                continue
            if self._save_one(result, label, cats):
                saved += 1
            else:
                failed += 1

        self.index = len(self.results)
        self.finish_review(extra_lines=[
            f'✅✅ 一键通过: 本次直接保存 {saved} 张',
        ] + ([f'⏭️ 因标签被清空而跳过（保持未标注）: {skipped} 张']
             if skipped else []) +
            ([f'⚠️ 保存失败: {failed} 张'] if failed else []))

    def _resolve_empty_save(self, result):
        """坏图预测但清空了所有问题标签：询问保存成什么。

        返回 '好图片' / '不确定'；返回 None 表示返回修改（不前进、不落盘）。
        """
        reply = QMessageBox.question(
            self, '未选择问题标签',
            f'模型将这张图判定为坏图（{result.get("label")}），'
            f'但你清空了所有问题标签。\n\n'
            f'「Yes」→ 保存为好图片；「No」→ 保存为不确定；'
            f'「Cancel」→ 返回修改标签。',
            QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
        if reply == QMessageBox.Yes:
            return '好图片'
        if reply == QMessageBox.No:
            return '不确定'
        return None

    def on_delete(self):
        """标注错误 → 删除标注（若存在），该图视为未标注"""
        result = self.results[self.index]
        self.annotation_manager.delete_annotation(result['image'])
        self.deleted_count += 1
        self.next_image()

    def next_image(self):
        self.index += 1
        if self.index >= len(self.results):
            self.finish_review()
        else:
            self.show_current()

    def finish_review(self, extra_lines=None):
        """复核结束，显示汇总

        extra_lines: 额外追加的汇总行（如「一键通过」的执行结果）。
        """
        reviewed = self.saved_count + self.deleted_count
        skipped = len(self.results) - reviewed
        lines = [
            '✅ 人工复核完成',
            '',
            f'💾 已保存标注: {self.saved_count} 张（含修改标签后保存）',
            f'🗑 已删除标注: {self.deleted_count} 张（视为未标注）',
        ]
        if extra_lines:
            lines.extend(extra_lines)
        if skipped > 0:
            lines.append(f'⏭️ 未复核（预测作废，保持未标注）: {skipped} 张')
        if self.failed_results:
            lines.append(f'⚠️ 预测失败跳过: {len(self.failed_results)} 张')
        QMessageBox.information(self, '复核完成', '\n'.join(lines))
        self.accept()
