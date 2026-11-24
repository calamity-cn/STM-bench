# views/main_window.py
import sys
import os
import json
import re
import random
from datetime import datetime
from typing import Dict, Optional
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import (QPixmap, QImage, QWheelEvent, QMouseEvent,
                         QDesktopServices, QKeySequence)

from config import Config
from utils.data_loader import DataLoader
from utils.scale_bar import ScaleBarDrawer
from core.annotation_manager import AnnotationManager
from core.training_manager import TrainingManager
from core.auto_labeler import AutoLabeler
from core.image_organizer import ImageOrganizer


#: 归档按钮下方的说明文字（语言切换时按 key 重新翻译）
ORGANIZE_HINT_TEXT = (
    '好图片 → images/good；坏图片 → images/bad/<类别>；\n'
    '一图多个坏问题时 → images/bad/<类别1>+<类别2>（如 blurry_image+unstable）；\n'
    '不确定保留在原文件夹（等待进一步区分）。\n'
    '归档不改变标注，统计与训练不受影响；'
    '分错了可直接在浏览里改分类再重训。'
)

#: 模型架构下拉框下方的说明（语言切换时按 key 重新翻译）
ARCHITECTURE_HINT_TEXT = (
    '四种架构共用同一输入（完整特征向量铺成方阵再放大成特征图），'
    '可直接比较学习能力；切换后需重新训练，保存/加载模型会自动识别架构。'
)


class TrainingWorker(QObject):
    """后台线程 worker：提取训练特征 + 训练模型（全程不碰任何 Qt 控件）。

    此前训练直接跑在主线程上，几分钟的前向/反向传播会把界面卡成"假死"，
    看起来像卡死其实还在跑。现在整体挪到工作线程，通过信号把进度发回
    主线程刷新进度条；取消请求由主线程置位，worker 每个 epoch 开始前检查。
    """

    status = pyqtSignal(str)                     # 'features' / 'train' 阶段切换
    feature_progress = pyqtSignal(int, int)      # 特征提取进度 (已处理, 总数)
    epoch = pyqtSignal(int, int, float, float)   # (epoch, 总epoch, train_acc, val_acc)
    finished_ok = pyqtSignal(bool, str)          # (是否成功, 结果消息)

    def __init__(self, annotation_manager, training_manager, architecture,
                 cancelled, binary: bool = False, binary_backend=None):
        super().__init__()
        self.annotation_manager = annotation_manager
        self.training_manager = training_manager
        self.architecture = architecture
        self.cancelled = cancelled               # 主线程可写的 [bool]
        self.binary = bool(binary)               # 二元分类（好/坏）口径
        self.binary_backend = binary_backend     # 二元后端：'gbdt' / 'cnn'

    def run(self):
        try:
            self.status.emit('features')
            features, labels = self.annotation_manager.get_training_data(
                progress_callback=lambda done, total:
                    self.feature_progress.emit(done, total),
                binary=self.binary,
            )
            self.status.emit('train')
            success, message = self.training_manager.train(
                features, labels, verbose=0,
                architecture=self.architecture,
                progress_callback=lambda epoch, total, train_acc, val_acc:
                    self.epoch.emit(epoch, total, train_acc, val_acc),
                cancel_check=lambda: self.cancelled[0],
                binary=self.binary,
                binary_backend=self.binary_backend,
            )
            self.finished_ok.emit(bool(success), message)
        except Exception as error:  # noqa: BLE001
            # 任何异常都不允许杀死线程：转成失败结果回主线程提示
            import traceback
            traceback.print_exc()
            self.finished_ok.emit(False, f'{type(error).__name__}: {error}')


class ImageLabel(QLabel):
    """自定义图像标签 - 支持缩放和拖拽"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent_window = parent
        
        # 缩放和拖拽参数
        self.zoom_level = 1.0
        self.zoom_min = 0.1
        self.zoom_max = 5.0
        self.drag_start_pos = None
        self.image_offset = [0, 0]
        self.original_pixmap = None
        self.display_pixmap = None
        self.user_zoomed = False
        
        # 启用鼠标追踪
        self.setMouseTracking(True)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet(
            "border: 2px solid gray; background-color: #f0f0f0;"
        )
        self.setMinimumHeight(320)
        self.setMinimumWidth(300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setScaledContents(False)
    
    def set_original_pixmap(self, pixmap):
        """设置原始图像"""
        self.original_pixmap = pixmap
        self.user_zoomed = False
        self.image_offset = [0, 0]
        self.drag_start_pos = None
        self._fit_to_window()
    
    def reset_view(self):
        """重置视图"""
        self.user_zoomed = False
        self.image_offset = [0, 0]
        self.drag_start_pos = None
        if self.original_pixmap is not None:
            self._fit_to_window()
    
    def wheelEvent(self, event: QWheelEvent):
        """鼠标滚轮缩放 - 仅在图片区域内生效"""
        if self.original_pixmap is None:
            return
        
        # 检查鼠标是否在图片区域内
        pos = event.position()
        if not self.rect().contains(pos.toPoint()):
            return
        
        # 检查鼠标是否在图像上（而不是空白区域）
        if self.pixmap() is None:
            return
        
        # 计算缩放因子
        delta = event.angleDelta().y()
        if delta > 0:
            new_zoom = self.zoom_level * 1.1
        else:
            new_zoom = self.zoom_level / 1.1
        
        # 限制缩放范围
        self.zoom_level = max(self.zoom_min, min(self.zoom_max, new_zoom))
        self.user_zoomed = True
        
        # 更新显示
        self._update_display()
    
    def mousePressEvent(self, event: QMouseEvent):
        """鼠标按下 - 开始拖拽"""
        if event.button() == Qt.LeftButton and self.original_pixmap is not None:
            self.drag_start_pos = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
    
    def mouseMoveEvent(self, event: QMouseEvent):
        """鼠标移动 - 拖拽"""
        if self.drag_start_pos is not None and self.original_pixmap is not None:
            delta = event.pos() - self.drag_start_pos
            self.image_offset[0] += delta.x()
            self.image_offset[1] += delta.y()
            self.drag_start_pos = event.pos()
            self._update_display()
    
    def mouseReleaseEvent(self, event: QMouseEvent):
        """鼠标释放 - 结束拖拽"""
        if event.button() == Qt.LeftButton:
            self.drag_start_pos = None
            self.setCursor(Qt.ArrowCursor)
    
    def enterEvent(self, event):
        """鼠标进入 - 改变光标"""
        self.setCursor(Qt.ArrowCursor)
    
    def leaveEvent(self, event):
        """鼠标离开 - 重置光标"""
        self.setCursor(Qt.ArrowCursor)
        self.drag_start_pos = None

    def resizeEvent(self, event):
        """窗口改变大小时，未手动缩放的图像保持最大适配显示。"""
        super().resizeEvent(event)
        if self.original_pixmap is not None and not self.user_zoomed:
            self._fit_to_window()

    def _fit_to_window(self):
        """计算能完整显示在标签内的最大缩放比例。"""
        if self.original_pixmap is None:
            return

        available_width = max(1, self.width() - 4)
        available_height = max(1, self.height() - 4)
        width_ratio = available_width / self.original_pixmap.width()
        height_ratio = available_height / self.original_pixmap.height()
        self.zoom_level = min(self.zoom_max, width_ratio, height_ratio)
        self._update_display()
    
    def _update_display(self):
        """更新图像显示（缩放和拖拽）"""
        if self.original_pixmap is None:
            return
        
        # 计算缩放后的尺寸
        scaled_width = int(self.original_pixmap.width() * self.zoom_level)
        scaled_height = int(self.original_pixmap.height() * self.zoom_level)
        
        # 缩放图像
        scaled_pixmap = self.original_pixmap.scaled(
            scaled_width, scaled_height,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        
        self.display_pixmap = scaled_pixmap
        
        # 获取标签尺寸
        label_width = self.width()
        label_height = self.height()
        
        # 清空并重新绘制
        self.clear()
        self.setPixmap(scaled_pixmap)
        self.setAlignment(Qt.AlignCenter)


#: 当前界面语言（模块级）：其他窗口（如自动标注复核窗口）按语言取文案
#: 以及读取主窗口的"上次坏图片选项"时需要它，避免多层 parent 穿透。
UI_LANGUAGE = 'zh'


def get_ui_language():
    """当前界面语言：'zh' 或 'en'"""
    return UI_LANGUAGE


def _sync_ui_language(lang):
    """把主窗口的语言同步到模块级状态（供其他窗口读取）"""
    global UI_LANGUAGE
    UI_LANGUAGE = 'en' if lang == 'en' else 'zh'


class MainWindow(QMainWindow):
    """STM图像标注应用主窗口"""
    
    def __init__(self):
        super().__init__()
        
        # 初始化各个管理器
        self.data_loader = DataLoader()
        self.annotation_manager = AnnotationManager()
        self.training_manager = TrainingManager()
        self.scale_bar_drawer = ScaleBarDrawer()
        
        # 数据存储
        self.image_files = []
        self.unarchived_files = []
        self.current_index = 0
        self.annotations = {}
        self.random_mode = False
        self.random_selection = []
        self.uncertain_mode = False   # 按序浏览所有不确定图片
        self.uncertain_list = []
        self.last_bad_categories = []
        self.current_json_data = None
        self.current_image_file = None
        self.is_loading = False
        
        # 当前图片的金属表面信息
        self.current_metal = ""
        
        # 语言设置 (默认中文)
        self.language = 'zh'

        # 分类模式：False = 多分类（好/坏原因），True = 二元（只分好/坏）。
        # 必须在 initUI 之前读入，按钮初始勾选态和模型加载都依赖它。
        self.binary_mode = QSettings('STMAnnotation', 'STMAnnotationSys').value(
            'model/binary_mode', False, type=bool
        )

        # 初始化UI
        self.initUI()
        self.load_models()
        self.setup_annotation_shortcuts()
        self.update_stats()
    
    def initUI(self):
        """初始化用户界面"""
        self.setWindowTitle(self._tr('STM图像标注与分类系统'))
        # 初始尺寸按屏幕可用区域收缩，避免窗口比屏幕还宽导致右侧内容显示不全
        self.setGeometry(*self._initial_window_geometry())
        self.setMinimumSize(960, 600)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(5)
        main_layout.setContentsMargins(5, 5, 5, 5)
        
        # 创建三个面板
        left_panel = self._create_left_panel()
        mid_panel = self._create_middle_panel()
        right_panel = self._create_right_panel()
        
        # 3:2:2 —— 图像区最宽，信息区/操作区按内容量分配，窗口缩放时同步收缩
        main_layout.addWidget(left_panel, stretch=3)
        main_layout.addWidget(mid_panel, stretch=2)
        main_layout.addWidget(right_panel, stretch=2)
        
        self.statusBar().showMessage(self._tr('就绪'))

    def _initial_window_geometry(self):
        """计算初始窗口位置与大小：优先 1600×900，屏幕放不下就收缩并居中。"""
        default_width, default_height = Config.WINDOW_WIDTH, Config.WINDOW_HEIGHT
        screen = QApplication.primaryScreen()
        if screen is None:
            return 100, 100, default_width, default_height

        available = screen.availableGeometry()
        width = min(default_width, int(available.width() * 0.96))
        height = min(default_height, int(available.height() * 0.92))
        # 屏幕很小时也不要缩到布局放不下（有下限，但仍不超过屏幕）
        width = min(max(width, 980), available.width())
        height = min(max(height, 620), available.height())

        x = available.x() + max(0, (available.width() - width) // 2)
        y = available.y() + max(0, (available.height() - height) // 2)
        return x, y, width, height
    
    def _create_left_panel(self) -> QWidget:
        """创建左侧面板 - 仅显示图像（带缩放和拖拽）"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(3)
        
        # 文件名显示
        self.filename_label = QLabel(self._tr('当前文件: 无'))
        self.filename_label.setStyleSheet(
            "background-color: #e8e8e8; padding: 6px; font-weight: bold; border: 1px solid #ccc; font-size: 12px;"
        )
        layout.addWidget(self.filename_label)

        # Notion 实验记录（当前图片日期前 3 天内的操作），懒加载、可缺席
        self.notion_records_btn = QPushButton('📜 ' + self._tr('实验记录'))
        self.notion_records_btn.setToolTip(self._tr(
            '查看当前图片拍摄日期前 3 天内（含当天）的实验操作记录'
            '（来自 notion csv）'))
        self.notion_records_btn.setStyleSheet(
            "background-color: #455A64; color: white; padding: 5px; "
            "border-radius: 3px; font-size: 12px; text-align: center;")
        self.notion_records_btn.setEnabled(False)
        self.notion_records_btn.clicked.connect(self.open_notion_records)
        layout.addWidget(self.notion_records_btn)
        
        # 提示信息
        self.hint_label = QLabel(self._tr('滚轮缩放 | 拖拽移动'))
        self.hint_label.setStyleSheet("color: #888; font-size: 11px; padding: 2px;")
        self.hint_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.hint_label)
        
        # 图像显示 - 使用自定义ImageLabel
        self.image_label = ImageLabel(self)
        layout.addWidget(self.image_label, stretch=1)
        
        return panel
    
    def _wrap_in_scroll(self, content: QWidget) -> QScrollArea:
        """把面板内容包进自适应滚动区。

        窗口高度足够时与普通布局无异（widgetResizable 让内容铺满宽度）；
        高度不够时出纵向滚动条，而不是把控件压扁——否则所有控件的
        最小高度之和会把窗口最小高度顶到超过 1080p 屏的可用高度，
        触发 QWindowsWindow::setGeometry 警告，且按钮文字互相重叠。
        """
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        # 视口透明，让面板原本的窗口底色透出来（避免滚动区默认白底）。
        # ⚠️ 必须用 ::viewport 选择器精确命中视口——不带选择器的
        # setStyleSheet('background: transparent;') 会级联到整个内容子树，
        # 把没有显式 background-color 的按钮（上一张/下一张只有 padding
        # 样式）一起变透明，Windows 原生样式下渲染成黑块。
        scroll.setStyleSheet(
            'QAbstractScrollArea::viewport { background: transparent; }')
        scroll.setWidget(content)
        return scroll

    def _create_middle_panel(self) -> QWidget:
        """创建中间面板 - 信息显示 + 导航控制（内容过高时自动滚动）"""
        panel = QWidget()
        panel.setMaximumWidth(520)
        panel.setMinimumWidth(300)
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._wrap_in_scroll(self._create_middle_content()))
        return panel

    def _create_middle_content(self) -> QWidget:
        """中间面板的滚动内容。"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(6)
        
        # ===== 扫描参数信息 =====
        info_group = QGroupBox('📋 ' + self._tr('扫描参数'))
        # 与下面 Features / Image Info 组一致的标题样式：QGroupBox 默认会把
        # 标题画在边框上沿，没有 margin-top 时标题会顶出面板上边缘被裁掉、
        # 并和第一行内容重叠（英文模式下 "Scan Parameters" 被切掉上半截）。
        info_group.setStyleSheet("""
            QGroupBox {
                background-color: #eeeeee;
                border: 1px solid #999999;
                border-radius: 4px;
                margin-top: 14px;
                padding: 16px 10px 8px 10px;
                font-weight: bold;
                font-size: 15px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                background-color: #eeeeee;
            }
        """)
        info_layout = QVBoxLayout()
        info_layout.setSpacing(2)
        info_layout.setContentsMargins(5, 5, 5, 5)
        
        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setMaximumHeight(35)
        self.info_text.setStyleSheet("font-family: Consolas; font-size: 12px; border: none; background-color: #f8f8f8; padding: 2px;")
        info_layout.addWidget(self.info_text)
        
        info_group.setLayout(info_layout)
        layout.addWidget(info_group)
        
        # ===== 提取的特征 =====
        feature_group = QGroupBox('🔬 ' + self._tr('特征值'))
        feature_group.setStyleSheet("""
            QGroupBox {
                background-color: #eeeeee;
                border: 1px solid #999999;
                border-radius: 4px;
                margin-top: 14px;
                padding: 16px 10px 8px 10px;
                font-weight: bold;
                font-size: 15px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                background-color: #eeeeee;
            }
        """)
        feature_layout = QVBoxLayout()
        feature_layout.setSpacing(2)
        feature_layout.setContentsMargins(5, 8, 5, 5)
        
        self.feature_text = QTextEdit()
        self.feature_text.setReadOnly(True)
        self.feature_text.setMaximumHeight(135)
        self.feature_text.setStyleSheet("font-family: Consolas; font-size: 12px; border: none; background-color: #f8f8f8; padding: 2px;")
        feature_layout.addWidget(self.feature_text)
        
        feature_group.setLayout(feature_layout)
        layout.addWidget(feature_group)
        
        # ===== 图像信息填写 =====
        info_group2 = QGroupBox('📋 ' + self._tr('图像信息'))
        info_group2.setStyleSheet("""
            QGroupBox {
                background-color: #eeeeee;
                border: 1px solid #999999;
                border-radius: 4px;
                margin-top: 14px;
                padding: 16px 10px 10px 10px;
                font-weight: bold;
                font-size: 15px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                background-color: #eeeeee;
            }
        """)
        info_layout2 = QGridLayout()
        info_layout2.setVerticalSpacing(5)
        info_layout2.setHorizontalSpacing(8)
        info_layout2.setContentsMargins(8, 8, 8, 8)
        
        # 仪器型号
        info_layout2.addWidget(QLabel(self._tr('仪器:')), 0, 0)
        self.instrument_edit = QLineEdit()
        self.instrument_edit.setPlaceholderText(self._tr('型号'))
        self.instrument_edit.setStyleSheet("font-size: 14px; padding: 6px;")
        info_layout2.addWidget(self.instrument_edit, 0, 1)
        
        # 测试分子
        info_layout2.addWidget(QLabel(self._tr('分子:')), 1, 0)
        self.molecule_edit = QLineEdit()
        self.molecule_edit.setPlaceholderText(self._tr('分子'))
        self.molecule_edit.setStyleSheet("font-size: 14px; padding: 6px;")
        info_layout2.addWidget(self.molecule_edit, 1, 1)

        # 测试温度根据文件名判断
        info_layout2.addWidget(QLabel(self._tr('温度:')), 2, 0)
        self.temperature_label = QLabel(self._tr('液氮（77K）'))
        self.temperature_label.setStyleSheet(
            "background-color: #f0f0f0; font-size: 14px; padding: 6px;"
        )
        info_layout2.addWidget(self.temperature_label, 2, 1)
        
        # 金属表面
        info_layout2.addWidget(QLabel(self._tr('金属:')), 3, 0)
        metal_layout = QHBoxLayout()
        self.metal_edit = QLineEdit()
        self.metal_edit.setPlaceholderText('Au(111)/Ag(111)/Cu(111)')
        self.metal_edit.setStyleSheet("background-color: #f0f0f0; font-size: 14px; padding: 6px;")
        metal_layout.addWidget(self.metal_edit)
        
        self.metal_manual_btn = QPushButton('✏️')
        self.metal_manual_btn.setFixedWidth(35)
        self.metal_manual_btn.setStyleSheet("background-color: #FF9800; color: white; font-size: 14px; padding: 6px;")
        self.metal_manual_btn.clicked.connect(self.manual_metal_input)
        metal_layout.addWidget(self.metal_manual_btn)
        
        info_layout2.addLayout(metal_layout, 3, 1)
        
        # 保存信息按钮
        self.save_info_btn = QPushButton('💾 ' + self._tr('保存信息'))
        self.save_info_btn.setStyleSheet("background-color: #4CAF50; color: white; padding: 8px; font-size: 14px; font-weight: bold; border-radius: 3px;")
        self.save_info_btn.clicked.connect(self.save_image_info)
        info_layout2.addWidget(self.save_info_btn, 4, 0, 1, 2)
        
        info_group2.setLayout(info_layout2)
        layout.addWidget(info_group2)
        
        # ===== 导航控件 =====
        nav_group = QGroupBox(self._tr('导航'))
        nav_group.setStyleSheet("""
            QGroupBox {
                background-color: #eeeeee;
                border: 1px solid #999999;
                border-radius: 4px;
                margin-top: 14px;
                padding: 16px 10px 10px 10px;
                font-weight: bold;
                font-size: 15px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                background-color: #eeeeee;
            }
        """)
        nav_layout = QVBoxLayout()
        nav_layout.setSpacing(5)
        nav_layout.setContentsMargins(8, 8, 8, 8)
        
        # 导航按钮行
        nav_btn_layout = QHBoxLayout()
        nav_btn_layout.setSpacing(5)
        self.prev_btn = QPushButton('◀ ' + self._tr('上一张'))
        self.prev_btn.setStyleSheet("padding: 8px; font-size: 14px;")
        self.next_btn = QPushButton(self._tr('下一张') + ' ▶')
        self.next_btn.setStyleSheet("padding: 8px; font-size: 14px;")
        self.index_label = QLabel('0/0')
        self.index_label.setAlignment(Qt.AlignCenter)
        self.index_label.setStyleSheet("font-size: 15px; font-weight: bold;")
        nav_btn_layout.addWidget(self.prev_btn)
        nav_btn_layout.addWidget(self.index_label)
        nav_btn_layout.addWidget(self.next_btn)
        nav_layout.addLayout(nav_btn_layout)
        
        # 随机模式
        random_layout = QHBoxLayout()
        random_layout.setSpacing(5)
        self.random_mode_btn = QPushButton('🎲 ' + self._tr('随机浏览模式'))
        self.random_mode_btn.setCheckable(True)
        self.random_mode_btn.toggled.connect(self.toggle_random_mode)
        self.random_mode_btn.setStyleSheet("""
            QPushButton { 
                background-color: #E0E0E0; 
                padding: 8px;
                border-radius: 3px;
                font-size: 14px;
            }
            QPushButton:checked { 
                background-color: #FF9800; 
                color: white;
                font-weight: bold;
            }
        """)
        self.random_count_label = QLabel(self._tr('随机选择: 0/0'))
        self.random_count_label.setStyleSheet("font-size: 14px; color: #666;")
        random_layout.addWidget(self.random_mode_btn)
        nav_layout.addLayout(random_layout)
        # 计数单独一行：和按钮同排会把导航组的最小宽度撑到 297px，
        # 窗口缩窄时中栏就放不下了（滚动条又是关掉的）。
        nav_layout.addWidget(self.random_count_label)

        # 跳到第一张未标注图片
        self.jump_unlabeled_btn = QPushButton(
            '⏭ ' + self._tr('跳到第一张未标注'))
        self.jump_unlabeled_btn.setToolTip(
            self._tr('按浏览顺序找到第一张还没有标注的图片并跳转过去'))
        self.jump_unlabeled_btn.setStyleSheet(
            "background-color: #1976D2; color: white; padding: 8px; "
            "border-radius: 3px; font-size: 14px; font-weight: bold;")
        self.jump_unlabeled_btn.clicked.connect(self.jump_to_first_unlabeled)
        nav_layout.addWidget(self.jump_unlabeled_btn)

        # 按序浏览所有不确定图片（重新参考批注）
        self.uncertain_review_btn = QPushButton(
            '❓ ' + self._tr('按序浏览所有不确定图片'))
        self.uncertain_review_btn.setToolTip(
            self._tr('把所有标注为不确定的图片按浏览顺序调出来，'
                     '重新参考批注（再点一次退出）'))
        self.uncertain_review_btn.setCheckable(True)
        # 用 clicked 而不是 toggled：程序里 setChecked 复位不会触发 clicked，
        # 避免进入/退出逻辑里改按钮状态造成信号递归
        self.uncertain_review_btn.clicked.connect(self.on_uncertain_review_clicked)
        self.uncertain_review_btn.setStyleSheet(
            "background-color: #7B1FA2; color: white; padding: 8px; "
            "border-radius: 3px; font-size: 14px; font-weight: bold;")
        nav_layout.addWidget(self.uncertain_review_btn)

        # 搜索图片（文件名 + 日期），Ctrl+F 唤起；旁边是按标签浏览（Ctrl+L）
        search_row = QHBoxLayout()
        search_row.setSpacing(6)
        self.search_btn = QPushButton('🔍 ' + self._tr('搜索图片'))
        self.search_btn.setToolTip(self._tr(
            '按文件名关键词和日期范围查找图片，双击结果直接跳转（Ctrl+F）'))
        self.search_btn.setStyleSheet(
            "background-color: #00897B; color: white; padding: 8px; "
            "border-radius: 3px; font-size: 14px; font-weight: bold;")
        self.search_btn.clicked.connect(self.open_image_search)
        search_row.addWidget(self.search_btn)

        self.label_browser_btn = QPushButton('🏷 ' + self._tr('按标签浏览'))
        self.label_browser_btn.setToolTip(self._tr(
            '勾选标签（模糊、噪音、模糊+噪音组合等），只看已判断为该标签的'
            '图片（Ctrl+L）'))
        self.label_browser_btn.setStyleSheet(
            "background-color: #00897B; color: white; padding: 8px; "
            "border-radius: 3px; font-size: 14px; font-weight: bold;")
        self.label_browser_btn.clicked.connect(self.open_label_browser)
        search_row.addWidget(self.label_browser_btn)
        nav_layout.addLayout(search_row)
        QShortcut(QKeySequence('Ctrl+F'), self, self.open_image_search)
        QShortcut(QKeySequence('Ctrl+L'), self, self.open_label_browser)
        
        nav_group.setLayout(nav_layout)
        layout.addWidget(nav_group)
        
        # ===== 数据目录 =====
        dir_group = QGroupBox(self._tr('数据目录'))
        dir_group.setStyleSheet("""
            QGroupBox {
                background-color: #eeeeee;
                border: 1px solid #999999;
                border-radius: 4px;
                margin-top: 14px;
                padding: 16px 10px 10px 10px;
                font-weight: bold;
                font-size: 15px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                background-color: #eeeeee;
            }
        """)
        dir_layout = QVBoxLayout()
        dir_layout.setSpacing(5)
        dir_layout.setContentsMargins(8, 8, 8, 8)
        
        # 图像文件夹
        img_dir_layout = QHBoxLayout()
        img_dir_layout.setSpacing(5)
        img_label = QLabel(self._tr('图像:'))
        img_label.setFixedWidth(40)
        img_label.setStyleSheet("font-size: 14px;")
        img_dir_layout.addWidget(img_label)
        self.image_dir_edit = QLineEdit()
        self.image_dir_edit.setStyleSheet("font-size: 13px; padding: 6px;")
        self.image_dir_edit.setText(Config.IMAGE_DIR)
        img_dir_layout.addWidget(self.image_dir_edit, stretch=1)
        self.image_dir_btn = QPushButton('📁')
        self.image_dir_btn.setFixedSize(28, 24)
        self.image_dir_btn.clicked.connect(lambda: self._select_folder(self.image_dir_edit))
        img_dir_layout.addWidget(self.image_dir_btn)
        dir_layout.addLayout(img_dir_layout)
        
        # JSON文件夹
        json_dir_layout = QHBoxLayout()
        json_dir_layout.setSpacing(5)
        json_label = QLabel('JSON:')
        json_label.setFixedWidth(40)
        json_label.setStyleSheet("font-size: 14px;")
        json_dir_layout.addWidget(json_label)
        self.json_dir_edit = QLineEdit()
        self.json_dir_edit.setStyleSheet("font-size: 13px; padding: 6px;")
        self.json_dir_edit.setText(Config.JSON_DIR)
        json_dir_layout.addWidget(self.json_dir_edit, stretch=1)
        self.json_dir_btn = QPushButton('📁')
        self.json_dir_btn.setFixedSize(28, 24)
        self.json_dir_btn.clicked.connect(lambda: self._select_folder(self.json_dir_edit))
        json_dir_layout.addWidget(self.json_dir_btn)
        dir_layout.addLayout(json_dir_layout)
        
        # 加载按钮
        self.load_btn = QPushButton('📂 ' + self._tr('加载数据'))
        self.load_btn.setStyleSheet("background-color: #2196F3; color: white; padding: 9px; font-size: 14px; font-weight: bold; border-radius: 3px;")
        self.load_btn.clicked.connect(self.load_data)
        dir_layout.addWidget(self.load_btn)
        
        dir_group.setLayout(dir_layout)
        layout.addWidget(dir_group)
        
        # 添加弹性空间
        layout.addStretch()
        
        # 连接信号
        self.prev_btn.clicked.connect(self.prev_image)
        self.next_btn.clicked.connect(self.next_image)
        
        return panel
    
    def _create_right_panel(self) -> QWidget:
        """创建右侧面板 - 分类和控制（内容过高时自动滚动，窗口自适应）"""
        panel = QWidget()
        panel.setMaximumWidth(430)
        panel.setMinimumWidth(270)
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._wrap_in_scroll(self._create_right_content()))
        return panel

    def _create_right_content(self) -> QWidget:
        """右侧面板的滚动内容。"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(8)
        
        # ===== 语言切换 =====
        lang_layout = QHBoxLayout()
        self.lang_label = QLabel('🌐 ' + self._tr('语言') + ':')
        lang_layout.addWidget(self.lang_label)
        self.lang_combo = QComboBox()
        self.lang_combo.addItems(['中文', 'English'])
        self.lang_combo.setStyleSheet("font-size: 12px; padding: 4px;")
        self.lang_combo.currentIndexChanged.connect(self.switch_language)
        lang_layout.addWidget(self.lang_combo)
        lang_layout.addStretch()
        layout.addLayout(lang_layout)
        
        # ===== 分类标题 =====
        self.title_label = QLabel('📊 ' + self._tr('图像分类'))
        self.title_label.setStyleSheet("font-size: 16px; font-weight: bold; padding-bottom: 5px;")
        layout.addWidget(self.title_label)
        
        # ===== 好图片按钮 =====
        self.good_btn = QPushButton('✅ ' + self._tr('好图片'))
        self.good_btn.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                font-size: 15px;
                padding: 14px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        self.good_btn.clicked.connect(lambda: self._annotate_image('好图片'))
        layout.addWidget(self.good_btn)

        # ===== 无用图像按钮 =====
        # 不具有评判价值的图像（空白扫描、探针未进隧道、纯噪声无表面信息等）
        # 归到这里：既不是好图，也不属于任何可归因的坏图类别。
        self.useless_btn = QPushButton('🚫 ' + self._tr('无用图像'))
        self.useless_btn.setStyleSheet("""
            QPushButton {
                background-color: #607D8B;
                color: white;
                font-size: 15px;
                padding: 14px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #546E7A;
            }
        """)
        self.useless_btn.setToolTip(self._tr('无用图像提示'))
        # 与 good_btn / uncertain_btn 保持一致：可勾选（submit_annotation 走勾选态），
        # 同时点击时直接提交（快捷键 9 亦直接提交）。
        self.useless_btn.setCheckable(True)
        self.useless_btn.clicked.connect(lambda: self._annotate_image('无用图像'))
        layout.addWidget(self.useless_btn)
        
        # ===== 不确定按钮 =====
        self.uncertain_btn = QPushButton('❓ ' + self._tr('不确定'))
        self.uncertain_btn.setStyleSheet("""
            QPushButton {
                background-color: #FFC107;
                color: black;
                font-size: 15px;
                padding: 14px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #FFB300;
            }
        """)
        self.uncertain_btn.clicked.connect(lambda: self._annotate_image('不确定'))
        layout.addWidget(self.uncertain_btn)
        
        # ===== 坏图片选项 - 一行一个 =====
        self.bad_group = QGroupBox('❌ ' + self._tr('坏图片 - 具体问题'))
        self.bad_group.setStyleSheet("""
            QGroupBox {
                background-color: #eeeeee;
                border: 1px solid #999999;
                border-radius: 4px;
                margin-top: 14px;
                padding: 16px 10px 10px 10px;
                font-weight: bold;
                font-size: 15px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                background-color: #eeeeee;
            }
        """)
        bad_layout = QVBoxLayout()
        bad_layout.setSpacing(5)
        bad_layout.setContentsMargins(8, 8, 8, 8)
        
        self.bad_buttons = []
        self.bad_button_map = {}
        for text, value in Config.BAD_IMAGE_CATEGORIES:
            btn = QPushButton(self._tr(text))
            btn.setCheckable(True)
            btn.setEnabled(True)
            btn.setFocusPolicy(Qt.StrongFocus)
            btn.setMinimumHeight(34)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #FFEBEE;
                    padding: 9px 12px;
                    border-radius: 4px;
                    font-size: 14px;
                    text-align: left;
                }
                QPushButton:checked {
                    background-color: #FF6B6B;
                    color: white;
                    font-weight: bold;
                }
                QPushButton:hover {
                    background-color: #FFCDD2;
                }
            """)
            bad_layout.addWidget(btn)
            self.bad_buttons.append(btn)
            self.bad_button_map[btn] = text
            btn.clicked.connect(lambda checked, button=btn: self._select_bad_category(button))
        
        self.bad_group.setLayout(bad_layout)
        self.bad_group.setEnabled(True)
        layout.addWidget(self.bad_group)

        self.copy_bad_categories_btn = QPushButton(self._tr('使用上次坏图片选项'))
        self.copy_bad_categories_btn.setMinimumHeight(34)
        self.copy_bad_categories_btn.setStyleSheet("background-color: #795548; color: white; padding: 8px; font-size: 13px; border-radius: 3px;")
        self.copy_bad_categories_btn.clicked.connect(self.apply_last_bad_categories)
        layout.addWidget(self.copy_bad_categories_btn)
        
        # ===== 提交按钮 =====
        self.submit_btn = QPushButton('📝 ' + self._tr('提交标注'))
        self.submit_btn.setStyleSheet("""
            QPushButton {
                background-color: #FF9800;
                color: white;
                font-size: 15px;
                padding: 14px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #F57C00;
            }
        """)
        self.submit_btn.clicked.connect(self.submit_annotation)
        layout.addWidget(self.submit_btn)

        # ===== 快捷键提示（数字键映射按登记顺序实时生成） =====
        self.shortcut_hint_label = QLabel(self._shortcut_hint_text())
        self.shortcut_hint_label.setWordWrap(True)
        self.shortcut_hint_label.setStyleSheet(
            'background-color: #FFF8E1; border: 1px solid #FFE082; '
            'border-radius: 3px; padding: 6px; color: #6D4C41; '
            'font-size: 12px;')
        layout.addWidget(self.shortcut_hint_label)
        
        # ===== 分隔线 =====
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        layout.addWidget(line)
        
        # ===== 预测结果 =====
        self.prediction_label = QLabel(self._tr('预测结果: 无'))
        self.prediction_label.setStyleSheet("font-size: 14px; font-weight: bold; padding: 8px; background-color: #f0f0f0; border-radius: 3px;")
        layout.addWidget(self.prediction_label)
        
        # ===== 统计信息 =====
        self.stats_label = QLabel('📊 ' + self._tr('标注统计: 已标注 0 张'))
        self.stats_label.setWordWrap(True)
        self.stats_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        self.stats_label.setStyleSheet("font-size: 13px; padding: 8px; background-color: #f5f5f5; border-radius: 3px;")
        layout.addWidget(self.stats_label)

        self.delete_annotations_btn = QPushButton(self._tr('删除标注统计'))
        self.delete_annotations_btn.setStyleSheet("background-color: #C62828; color: white; padding: 8px; font-size: 12px; border-radius: 3px;")
        self.delete_annotations_btn.clicked.connect(self.delete_all_annotations)
        layout.addWidget(self.delete_annotations_btn)

        # ===== 按分类归档图片 =====
        self.organize_btn = QPushButton('📂 ' + self._tr('按分类归档图片'))
        self.organize_btn.setStyleSheet("""
            QPushButton {
                background-color: #00897B;
                color: white;
                font-size: 14px;
                padding: 12px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #00796B;
            }
        """)
        self.organize_btn.clicked.connect(self.organize_images)
        layout.addWidget(self.organize_btn)

        self.organize_hint_label = QLabel(self._tr(ORGANIZE_HINT_TEXT))
        self.organize_hint_label.setWordWrap(True)
        # 换行标签让布局忽略它的水平 sizeHint，否则中文长句会把右栏撑宽
        self.organize_hint_label.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Preferred
        )
        self.organize_hint_label.setStyleSheet(
            "font-size: 11px; color: #666; padding: 2px 4px;"
        )
        layout.addWidget(self.organize_hint_label)

        # ===== 模型架构选择 =====
        arch_layout = QHBoxLayout()
        arch_layout.setSpacing(4)

        self.arch_label = QLabel(self._tr('模型架构'))
        self.arch_label.setStyleSheet("font-size: 12px; color: #333;")
        arch_layout.addWidget(self.arch_label)

        self.arch_combo = QComboBox()
        self.arch_combo.setStyleSheet("font-size: 12px; padding: 3px;")
        # 下拉项的完整说明较长，若让 QComboBox 按内容取最小宽度会把面板撑宽，
        # 导致整个窗口横向显示不全 —— 这里允许收缩，说明放到 tooltip 里。
        self.arch_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.arch_combo.setMinimumContentsLength(12)
        self._fill_architecture_combo()
        self.arch_combo.currentIndexChanged.connect(
            lambda _index: self._update_architecture_hint()
        )
        arch_layout.addWidget(self.arch_combo, 1)

        # 二元分类开关：勾选后只区分好图/坏图（不判断坏的原因）
        # 单独成行：放进架构行会把中栏最小宽度撑大 68px，1024 宽下右栏被挤压裁切
        self.binary_mode_btn = QPushButton(self._tr('二元分类'))
        self.binary_mode_btn.setCheckable(True)
        self.binary_mode_btn.setChecked(self.binary_mode)
        self.binary_mode_btn.setToolTip(self._tr(
            '二元分类模式：模型只判断好图/坏图，不判断坏的原因。'
            '两种模式使用各自独立的模型文件，切换后需训练或加载对应模型。'
        ))
        self.binary_mode_btn.setStyleSheet("""
            QPushButton {
                background-color: #E0E0E0;
                padding: 4px 10px;
                border-radius: 3px;
                font-size: 12px;
            }
            QPushButton:checked {
                background-color: #5D4037;
                color: white;
                font-weight: bold;
            }
        """)
        self.binary_mode_btn.toggled.connect(self.on_binary_mode_toggled)
        binary_row = QHBoxLayout()
        binary_row.setSpacing(4)
        binary_row.addWidget(self.binary_mode_btn)
        binary_row.addStretch(1)
        layout.addLayout(binary_row)

        layout.addLayout(arch_layout)

        self.arch_hint_label = QLabel(self._tr(ARCHITECTURE_HINT_TEXT))
        self.arch_hint_label.setWordWrap(True)
        self.arch_hint_label.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Preferred
        )
        self.arch_hint_label.setStyleSheet(
            "font-size: 11px; color: #666; padding: 2px 4px;"
        )
        layout.addWidget(self.arch_hint_label)
        self._sync_binary_backend_ui()
        
        # ===== 按钮行 =====
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(4)
        
        self.train_btn = QPushButton(self._tr('训练模型'))
        self.train_btn.setStyleSheet("background-color: #9C27B0; color: white; padding: 8px; font-size: 12px; border-radius: 3px;")
        self.train_btn.clicked.connect(self.train_model)
        btn_layout.addWidget(self.train_btn)
        
        self.predict_btn = QPushButton(self._tr('预测'))
        self.predict_btn.setEnabled(False)
        self.predict_btn.setStyleSheet("background-color: #FFA500; color: white; padding: 8px; font-size: 12px; border-radius: 3px;")
        self.predict_btn.clicked.connect(self.predict_current)
        btn_layout.addWidget(self.predict_btn)
        
        self.auto_label_btn = QPushButton(self._tr('自动标注'))
        self.auto_label_btn.setStyleSheet("background-color: #E91E63; color: white; padding: 8px; font-size: 12px; border-radius: 3px;")
        self.auto_label_btn.clicked.connect(self.open_auto_label_dialog)
        btn_layout.addWidget(self.auto_label_btn)
        
        self.report_btn = QPushButton(self._tr('报告'))
        self.report_btn.setStyleSheet("background-color: #2196F3; color: white; padding: 8px; font-size: 12px; border-radius: 3px;")
        self.report_btn.clicked.connect(self.generate_report)
        btn_layout.addWidget(self.report_btn)
        
        layout.addLayout(btn_layout)
        
        # ===== 保存和加载模型按钮 =====
        model_layout = QHBoxLayout()
        model_layout.setSpacing(4)
        self.save_model_btn = QPushButton(self._tr('保存模型'))
        self.save_model_btn.setStyleSheet("background-color: #3F51B5; color: white; padding: 8px; font-size: 12px; border-radius: 3px;")
        self.save_model_btn.clicked.connect(self.save_model)
        model_layout.addWidget(self.save_model_btn)
        
        self.load_model_btn = QPushButton(self._tr('加载模型'))
        self.load_model_btn.setStyleSheet("background-color: #607D8B; color: white; padding: 8px; font-size: 12px; border-radius: 3px;")
        self.load_model_btn.clicked.connect(self.load_model_from_file)
        model_layout.addWidget(self.load_model_btn)

        self.delete_model_btn = QPushButton(self._tr('删除模型'))
        self.delete_model_btn.setStyleSheet("background-color: #D32F2F; color: white; padding: 8px; font-size: 12px; border-radius: 3px;")
        self.delete_model_btn.clicked.connect(self.delete_model)
        model_layout.addWidget(self.delete_model_btn)
        
        layout.addLayout(model_layout)
        
        # 添加弹性空间
        layout.addStretch()
        
        return panel
    
    def _tr(self, text):
        """翻译函数"""
        translations = {
            'zh': {
                '当前文件: 无': '当前文件: 无',
                '当前文件': '当前文件',
                'STM图像标注与分类系统': 'STM图像标注与分类系统',
                '就绪': '就绪',
                '随机模式': '随机模式',
                '张图片': '张图片',
                '退出随机模式': '退出随机模式',
                '不确定浏览': '不确定浏览',
                '按顺序重新批注': '按顺序重新批注',
                '语言': '语言',
                '当前：': '当前：',
                '已加载图像': '已加载图像',
                '匹配率': '匹配率',
                '其中已归档': '其中已归档',
                '二元分类': '二元分类',
                '二元分类（好/坏）': '二元分类（好/坏）',
                '多分类': '多分类',
                '已加载对应模型': '已加载对应模型',
                '未找到对应模型，请先训练': '未找到对应模型，请先训练',
                '二元分类模式：模型只判断好图/坏图，不判断坏的原因。两种模式使用各自独立的模型文件，切换后需训练或加载对应模型。':
                    '二元分类模式：模型只判断好图/坏图，不判断坏的原因。两种模式使用各自独立的模型文件，切换后需训练或加载对应模型。',
                '已加载预训练模型': '已加载预训练模型',
                '坏图片': '坏图片',
                '滚轮缩放 | 拖拽移动': '滚轮缩放 | 拖拽移动',
                '扫描参数': '扫描参数',
                '特征值': '特征值',
                '图像信息': '图像信息',
                '仪器:': '仪器:',
                '型号': '型号',
                '分子:': '分子:',
                '分子': '分子',
                '温度:': '温度:',
                '室温': '室温',
                '液氮（77K）': '液氮（77K）',
                '金属:': '金属:',
                '保存信息': '保存信息',
                '导航': '导航',
                '上一张': '上一张',
                '下一张': '下一张',
                '跳到第一张未标注': '跳到第一张未标注',
                '按浏览顺序找到第一张还没有标注的图片并跳转过去': '按浏览顺序找到第一张还没有标注的图片并跳转过去',
                '请先加载数据': '请先加载数据',
                '全部图片都已标注完成，没有未标注的图片了': '全部图片都已标注完成，没有未标注的图片了',
                '随机浏览模式': '随机浏览模式',
                '按序浏览所有不确定图片': '按序浏览所有不确定图片',
                '把所有标注为不确定的图片按浏览顺序调出来，重新参考批注（再点一次退出）':
                    '把所有标注为不确定的图片按浏览顺序调出来，重新参考批注（再点一次退出）',
                '退出不确定浏览': '退出不确定浏览',
                '没有标注为不确定的图片': '没有标注为不确定的图片',
                '已到最后一张不确定图片': '已到最后一张不确定图片',
                '全部不确定图片已重新批注完毕': '全部不确定图片已重新批注完毕',
                '随机选择: 0/0': '随机选择: 0/0',
                '数据目录': '数据目录',
                '图像:': '图像:',
                '加载数据': '加载数据',
                '语言': '语言',
                '图像分类': '图像分类',
                '好图片': '好图片',
                '无用图像': '无用图像',
                '无用图像提示': '不具有评判价值的图像（空白扫描、探针未进隧道、纯噪声无表面信息等）。\n单独归档到 images/useless/，且不参与模型训练。',
                '无用': '无用',
                '不确定': '不确定',
                '坏图片 - 具体问题': '坏图片 - 具体问题',
                '提交标注': '提交标注',
                '预测结果: 无': '预测结果: 无',
                '标注统计: 已标注 0 张': '标注统计: 已标注 0 张',
                '删除标注统计': '删除标注统计',
                '按分类归档图片': '按分类归档图片',
                ORGANIZE_HINT_TEXT: (
                    '好图片 → images/good；无用图像 → images/useless；坏图片 → images/bad/<类别>；\n'
                    '一图多个坏问题时 → images/bad/<类别1>+<类别2>（如 blurry_image+unstable）；\n'
                    '不确定保留在原文件夹（等待进一步区分）。\n'
                    '归档不改变标注，统计与训练不受影响（无用图像不参与训练）；'
                    '分错了可直接在浏览里改分类再重训。'
                ),
                '确认归档图片': '确认归档图片',
                '归档图片': '归档图片',
                '查看报告': '查看报告',
                '已在归档目录': '已在归档目录',
                '已标注图片': '已标注图片',
                '未分类': '未分类',
                '占坏图比例，多问题图片会在多个原因中各计一次':
                    '占坏图比例，多问题图片会在多个原因中各计一次',
                '详细报告已生成': '详细报告已生成（可在弹窗「显示详细信息」中查看路径）',
                '报告已保存到': '报告已保存到',
                '归档完成': '归档完成',
                '归档失败': '归档失败',
                '没有可归档的图片': '没有可归档的图片',
                '请确认要执行的操作：': '请确认要执行的操作：',
                '移动图片': '移动图片',
                '已归档': '已归档',
                '留在原处': '留在原处',
                '处理失败': '处理失败',
                '已归档的图片': '已归档的图片',
                '优化操作': '优化操作',
                '把已归档图片移回原文件夹': '把已归档图片移回原文件夹',
                '还原归档图片': '还原归档图片',
                '确认还原归档图片': '确认还原归档图片',
                '还原': '还原',
                '还原归档成功': '还原归档成功',
                '已还原': '已还原',
                '之前归档的图片已移回原文件夹，并保留原分类': '之前归档的图片已移回原文件夹，并保留原分类',
                '同步还原的配套文件': '同步还原的配套文件',
                '没有找到已归档的图片': '没有找到已归档的图片',
                '确认删除标注': '确认删除标注',
                '确定要删除所有标注数据吗？此操作不可恢复。': '确定要删除所有标注数据吗？此操作不可恢复。',
                '标注统计已删除': '标注统计已删除',
                '删除标注文件失败': '删除标注文件失败',
                '未找到标注数据': '未找到标注数据',
                '使用上次坏图片选项': '使用上次坏图片选项',
                '把上次提交的坏图片问题一键套用到当前图片': '把上次提交的坏图片问题一键套用到当前图片',
                '暂无上次坏图片选项': '暂无上次坏图片选项',
                '没有未标注的图片': '没有未标注的图片',
                '随机模式中的未标注图片已处理完毕': '随机模式中的未标注图片已处理完毕',
                '训练模型': '训练模型',
                '预测': '预测',
                '自动标注': '自动标注',
                '报告': '报告',
                '保存模型': '保存模型',
                '加载模型': '加载模型',
                '删除模型': '删除模型',
                '模型架构': '模型架构',
                '实验记录': '实验记录',
                '条': '条',
                '查看当前图片拍摄日期前 3 天内（含当天）的实验操作记录（来自 notion csv）':
                    '查看当前图片拍摄日期前 3 天内（含当天）的实验操作记录（来自 notion csv）',
                '当前图片日期前 3 天内没有实验记录':
                    '当前图片日期前 3 天内没有实验记录',
                '未找到实验记录目录（notion csv）': '未找到实验记录目录（notion csv）',
                '搜索图片': '搜索图片',
                '搜索结果': '搜索结果',
                '按文件名关键词和日期范围查找图片，双击结果直接跳转（Ctrl+F）':
                    '按文件名关键词和日期范围查找图片，双击结果直接跳转（Ctrl+F）',
                ARCHITECTURE_HINT_TEXT: ARCHITECTURE_HINT_TEXT,
                '确认删除模型': '确认删除模型',
                '确定要删除已保存的模型数据吗？此操作不可恢复。': '确定要删除已保存的模型数据吗？此操作不可恢复。',
                '模型数据已删除': '模型数据已删除',
                '删除模型文件失败': '删除模型文件失败',
                '仪器故障': '仪器故障',
                '噪音过大': '噪音过大',
                '针尖问题': '针尖问题',
                '漂移': '漂移',
                '图像模糊': '图像模糊',
                '不稳定': '不稳定',
                '其他问题': '其他问题',
                '已标注': '已标注',
                '未标注': '未标注',
                '未知': '未知',
                '张': '张',
                '好': '好',
                '坏': '坏',
                '不确定': '不确定',
                '请选择坏图片的具体问题': '请选择坏图片的具体问题',
                '请选择图片分类（好图片、不确定或坏图片的具体问题）': '请选择图片分类（好图片、不确定或坏图片的具体问题）',
                '金属表面未填写，是否继续？\n\n建议填写完整信息以便后续分析。': '金属表面未填写，是否继续？\n\n建议填写完整信息以便后续分析。',
                '需要至少': '需要至少',
                '个标注样本': '个标注样本',
                '当前只有': '当前只有',
                '个': '个',
                '训练模型中，请稍候...': '训练模型中，请稍候...',
                '取消': '取消',
                '提示': '提示',
                '已有训练任务在进行中，请等它结束或取消后再开始。':
                    '已有训练任务在进行中，请等它结束或取消后再开始。',
                '正在提取训练特征…': '正在提取训练特征…',
                '提取训练特征中': '提取训练特征中',
                '正在停止训练…': '正在停止训练…',
                '正在停止训练…（当前 epoch 结束后生效，最多再等一两分钟）':
                    '正在停止训练…（当前 epoch 结束后生效，最多再等一两分钟）',
                '训练': '训练',
                '验证': '验证',
                '模型训练完成': '模型训练完成',
                '判定阈值': '判定阈值',
                '训练仍在后台进行，退出将中止训练（当前 epoch 结束后停止）。\n确定要退出吗？':
                    '训练仍在后台进行，退出将中止训练（当前 epoch 结束后停止）。\n确定要退出吗？',
                '成功': '成功',
                '训练失败': '训练失败',
                '模型已保存': '模型已保存',
                '选择模型文件': '选择模型文件',
                '模型加载成功': '模型加载成功',
                '模型加载失败': '模型加载失败',
                '请先加载图像数据': '请先加载图像数据',
                '特征提取失败': '特征提取失败',
                '预测结果': '预测结果',
                '置信度': '置信度',
                '预测失败': '预测失败',
                '没有标注数据，请先标注图片': '没有标注数据，请先标注图片',
                '标注报告已生成': '标注报告已生成',
                '保存位置': '保存位置',
                '统计摘要': '统计摘要',
                '总图片数': '总图片数',
                '坏图片原因分布': '坏图片原因分布',
                '没有坏图片': '没有坏图片',
                '金属表面分布': '金属表面分布',
                '报告已生成': '报告已生成',
                '生成报告失败': '生成报告失败',
                '确认退出': '确认退出',
                '确定要退出程序吗？\n所有标注已自动保存。': '确定要退出程序吗？\n所有标注已自动保存。',
                '请先加载图片': '请先加载图片',
                '请至少填写一项信息': '请至少填写一项信息',
                '手动输入金属表面': '手动输入金属表面',
                '请输入金属表面:': '请输入金属表面:',
                '其他': '其他',
                '如果选择"其他"，请在这里输入': '如果选择"其他"，请在这里输入',
                '确定': '确定',
                '请输入金属名称': '请输入金属名称',
                '信息已保存': '信息已保存',
                '请先运行自动标注模式生成随机选择列表': '请先运行自动标注模式生成随机选择列表',
                '未找到对应的JSON文件': '未找到对应的JSON文件',
                '无特征数据': '无特征数据',
                '无法加载图像': '无法加载图像',
                '加载错误': '加载错误',
                '滚轮缩放 | 拖拽移动': '滚轮缩放 | 拖拽移动',
            },
            'en': {
                '当前文件: 无': 'Current File: None',
                '当前文件': 'Current File',
                'STM图像标注与分类系统': 'STM Image Annotation & Classification System',
                '就绪': 'Ready',
                '随机模式': 'Random mode',
                '张图片': 'images',
                '退出随机模式': 'Exited random mode',
                '不确定浏览': 'Uncertain review',
                '按顺序重新批注': 're-annotate in order',
                '语言': 'Language',
                '当前：': 'Current: ',
                '已加载图像': 'Images loaded',
                '匹配率': 'match rate',
                '其中已归档': 'archived',
                '二元分类': 'Binary',
                '二元分类（好/坏）': 'Binary (good/bad)',
                '多分类': 'Multi-class',
                '已加载对应模型': 'model loaded',
                '未找到对应模型，请先训练': 'No model found for this mode, train first',
                '二元分类模式：模型只判断好图/坏图，不判断坏的原因。两种模式使用各自独立的模型文件，切换后需训练或加载对应模型。':
                    'Binary mode: the model only decides good vs bad, without '
                    'identifying the problem. Each mode keeps its own model '
                    'file; after switching, train or load the matching model.',
                '已加载预训练模型': 'Pre-trained model loaded',
                '坏图片': 'Bad Image',
                '滚轮缩放 | 拖拽移动': 'Scroll to zoom | Drag to pan',
                '扫描参数': 'Scan Parameters',
                '特征值': 'Features',
                '图像信息': 'Image Info',
                '仪器:': 'Instrument:',
                '型号': 'Model',
                '分子:': 'Molecule:',
                '分子': 'Molecule',
                '温度:': 'Temperature:',
                '室温': 'Room temperature',
                '液氮（77K）': 'Liquid nitrogen (77K)',
                '金属:': 'Metal:',
                '保存信息': 'Save Info',
                '导航': 'Navigation',
                '上一张': 'Previous',
                '下一张': 'Next',
                '跳到第一张未标注': 'Jump to First Unlabeled',
                '按浏览顺序找到第一张还没有标注的图片并跳转过去': 'Jump to the first image that has not been labeled yet',
                '请先加载数据': 'Please load data first',
                '全部图片都已标注完成，没有未标注的图片了': 'All images are labeled — no unlabeled image left',
                '随机浏览模式': 'Random Mode',
                '按序浏览所有不确定图片': 'Browse All Uncertain Images',
                '把所有标注为不确定的图片按浏览顺序调出来，重新参考批注（再点一次退出）':
                    'Bring up all images labeled uncertain in browse order '
                    'for re-review (click again to exit)',
                '退出不确定浏览': 'Exit Uncertain Review',
                '没有标注为不确定的图片': 'No images labeled uncertain',
                '已到最后一张不确定图片': 'Already at the last uncertain image',
                '全部不确定图片已重新批注完毕':
                    'All uncertain images have been re-annotated',
                '随机选择: 0/0': 'Random: 0/0',
                '数据目录': 'Data Directory',
                '图像:': 'Image:',
                '加载数据': 'Load Data',
                '语言': 'Language',
                '图像分类': 'Image Classification',
                '好图片': 'Good Image',
                '无用图像': 'Useless Image',
                '无用图像提示': 'Images with no evaluation value (blank scans, tip not in '
                              'tunneling, pure noise with no surface info).\n'
                              'Archived separately into images/useless/ and excluded from training.',
                '无用': 'Useless',
                '不确定': 'Uncertain',
                '坏图片 - 具体问题': 'Bad Image - Specific Issue',
                '提交标注': 'Submit Annotation',
                '预测结果: 无': 'Prediction: None',
                '标注统计: 已标注 0 张': 'Annotated: 0 images',
                '删除标注统计': 'Delete Annotation Statistics',
                '按分类归档图片': 'Organize Images by Class',
                ORGANIZE_HINT_TEXT: (
                    'Good → images/good; Useless → images/useless; Bad → images/bad/<category>;\n'
                    'Multiple issues → images/bad/<cat1>+<cat2> (e.g. blurry_image+unstable);\n'
                    'Uncertain stays in the original folder (to be sorted later).\n'
                    'Organizing does not change labels — stats and training are '
                    'unaffected (useless images are excluded from training). Wrongly '
                    'classified? Just re-label it in the browser.'
                ),
                '确认归档图片': 'Confirm Image Organizing',
                '归档图片': 'Organize Images',
                '查看报告': 'View Report',
                '已在归档目录': 'Already archived',
                '已标注图片': 'Annotated images',
                '未分类': 'Uncategorized',
                '占坏图比例，多问题图片会在多个原因中各计一次':
                    '% of bad images; multi-issue images count in each reason',
                '详细报告已生成': 'Detailed report generated (see details for the path)',
                '报告已保存到': 'Report saved to',
                '归档完成': 'Organizing finished',
                '归档失败': 'Organizing failed',
                '没有可归档的图片': 'No images to organize',
                '请确认要执行的操作：': 'Please confirm the operation:',
                '移动图片': 'Move images',
                '已归档': 'Moved',
                '留在原处': 'Kept in place',
                '处理失败': 'Failed',
                '已归档的图片': 'Archived images',
                '优化操作': 'Advanced',
                '把已归档图片移回原文件夹': 'Move archived images back to the original folder',
                '还原归档图片': 'Restore Archived Images',
                '确认还原归档图片': 'Confirm Restore',
                '还原': 'Restore',
                '还原归档成功': 'Restore finished',
                '已还原': 'Restored',
                '之前归档的图片已移回原文件夹，并保留原分类': 'Archived images were moved back and their labels were kept',
                '同步还原的配套文件': 'Sidecar files restored',
                '没有找到已归档的图片': 'No archived images found',
                '确认删除标注': 'Confirm Annotation Deletion',
                '确定要删除所有标注数据吗？此操作不可恢复。': 'Delete all annotation data? This action cannot be undone.',
                '标注统计已删除': 'Annotation statistics deleted',
                '删除标注文件失败': 'Failed to delete annotation files',
                '未找到标注数据': 'No annotation data found',
                '使用上次坏图片选项': 'Use Previous Bad Image Options',
                '把上次提交的坏图片问题一键套用到当前图片': 'Apply the previous bad-image problems to this image',
                '暂无上次坏图片选项': 'No previous bad image options',
                '没有未标注的图片': 'No unannotated images',
                '随机模式中的未标注图片已处理完毕': 'All unannotated images in random mode have been processed',
                '训练模型': 'Train Model',
                '预测': 'Predict',
                '自动标注': 'Auto Label',
                '报告': 'Report',
                '保存模型': 'Save Model',
                '加载模型': 'Load Model',
                '删除模型': 'Delete Model',
                '模型架构': 'Model architecture',
                '实验记录': 'Records',
                '条': '',
                '查看当前图片拍摄日期前 3 天内（含当天）的实验操作记录（来自 notion csv）':
                    'Experiment operations within 3 days before the image date '
                    '(from the notion csv records)',
                '当前图片日期前 3 天内没有实验记录':
                    'No experiment records within 3 days before the image date',
                '未找到实验记录目录（notion csv）':
                    'Experiment-record folder (notion csv) not found',
                '搜索图片': 'Search Images',
                '按标签浏览': 'Browse by Label',
                '标签筛选结果': 'Label filter results',
                '勾选标签（模糊、噪音、模糊+噪音组合等），只看已判断为该标签的图片（Ctrl+L）':
                    'Check labels (blur, noise, blur+noise combo, etc.) to '
                    'view only images judged as that label (Ctrl+L)',
                '搜索结果': 'Search results',
                '按文件名关键词和日期范围查找图片，双击结果直接跳转（Ctrl+F）':
                    'Find images by filename keyword and date range; '
                    'double-click a result to jump (Ctrl+F)',
                ARCHITECTURE_HINT_TEXT: (
                    'All four architectures share the same input (the full feature '
                    'vector laid out as a square and upscaled to a feature map), so '
                    'their learning ability is directly comparable. Retrain after '
                    'switching; saved models remember their architecture.'
                ),
                '确认删除模型': 'Confirm Model Deletion',
                '确定要删除已保存的模型数据吗？此操作不可恢复。': 'Delete the saved model data? This action cannot be undone.',
                '模型数据已删除': 'Model data deleted',
                '删除模型文件失败': 'Failed to delete model files',
                '仪器故障': 'Instrument Failure',
                '噪音过大': 'Excessive Noise',
                '针尖问题': 'Tip Problem',
                '漂移': 'Drift',
                '图像模糊': 'Blurry Image',
                '不稳定': 'Unstable',
                '其他问题': 'Other',
                '已标注': 'Annotated',
                '未标注': 'Unannotated',
                '未知': 'Unknown',
                '张': 'images',
                '好': 'Good',
                '坏': 'Bad',
                '不确定': 'Uncertain',
                '请选择坏图片的具体问题': 'Please select the specific issue for bad image',
                '请选择图片分类（好图片、不确定或坏图片的具体问题）': 'Please select image classification (Good, Uncertain, or Bad with specific issue)',
                '金属表面未填写，是否继续？\n\n建议填写完整信息以便后续分析。': 'Metal surface not filled. Continue?\n\nIt is recommended to fill in complete information for better analysis.',
                '需要至少': 'At least',
                '个标注样本': 'annotated samples are required',
                '当前只有': 'Currently only',
                '个': '',
                '训练模型中，请稍候...': 'Training model, please wait...',
                '取消': 'Cancel',
                '提示': 'Notice',
                '已有训练任务在进行中，请等它结束或取消后再开始。':
                    'A training task is already running. Wait for it to '
                    'finish or cancel it first.',
                '正在提取训练特征…': 'Extracting training features…',
                '提取训练特征中': 'Extracting features',
                '正在停止训练…': 'Stopping training…',
                '正在停止训练…（当前 epoch 结束后生效，最多再等一两分钟）':
                    'Stopping… (takes effect after the current epoch, '
                    'may take a minute or two)',
                '训练': 'Train',
                '验证': 'Val',
                '模型训练完成': 'Model training completed',
                '判定阈值': 'decision threshold',
                '训练仍在后台进行，退出将中止训练（当前 epoch 结束后停止）。\n确定要退出吗？':
                    'Training is still running in the background; quitting '
                    'will stop it (after the current epoch).\nQuit anyway?',
                '成功': 'Success',
                '训练失败': 'Training failed',
                '模型已保存': 'Model saved',
                '选择模型文件': 'Select model file',
                '模型加载成功': 'Model loaded successfully',
                '模型加载失败': 'Model load failed',
                '请先加载图像数据': 'Please load image data first',
                '特征提取失败': 'Feature extraction failed',
                '预测结果': 'Prediction',
                '置信度': 'Confidence',
                '预测失败': 'Prediction failed',
                '没有标注数据，请先标注图片': 'No annotation data, please annotate images first',
                '标注报告已生成': 'Annotation report generated',
                '保存位置': 'Saved at',
                '统计摘要': 'Summary',
                '总图片数': 'Total images',
                '坏图片原因分布': 'Bad image reasons',
                '没有坏图片': 'No bad images',
                '金属表面分布': 'Metal surface distribution',
                '报告已生成': 'Report generated',
                '生成报告失败': 'Report generation failed',
                '确认退出': 'Confirm exit',
                '确定要退出程序吗？\n所有标注已自动保存。': 'Are you sure you want to exit?\nAll annotations have been saved.',
                '请先加载图片': 'Please load an image first',
                '请至少填写一项信息': 'Please fill in at least one field',
                '手动输入金属表面': 'Manual Metal Input',
                '请输入金属表面:': 'Enter metal surface:',
                '其他': 'Other',
                '如果选择"其他"，请在这里输入': 'If "Other", please enter here',
                '确定': 'OK',
                '请输入金属名称': 'Please enter metal name',
                '信息已保存': 'Info saved',
                '请先运行自动标注模式生成随机选择列表': 'Please run Auto Label mode first to generate random selection',
                '未找到对应的JSON文件': 'No matching JSON file found',
                '无特征数据': 'No feature data',
                '无法加载图像': 'Cannot load image',
                '加载错误': 'Load error',
                '滚轮缩放 | 拖拽移动': 'Scroll to zoom | Drag to pan',
            }
        }
        
        if self.language == 'zh':
            return translations['zh'].get(text, text)
        else:
            return translations['en'].get(text, text)
    
    def switch_language(self, index):
        """切换语言"""
        if index == 0:
            self.language = 'zh'
        else:
            self.language = 'en'
        _sync_ui_language(self.language)
        self.update_ui_language()
    
    def update_ui_language(self):
        """更新UI语言"""
        # 更新文件名标签
        self.filename_label.setText(self._filename_label_text())
        self.setWindowTitle(self._tr('STM图像标注与分类系统'))
        if hasattr(self, 'lang_label'):
            self.lang_label.setText('🌐 ' + self._tr('语言') + ':')
        if hasattr(self, 'binary_mode_btn'):
            self.binary_mode_btn.setText(self._tr('二元分类'))
            self.binary_mode_btn.setToolTip(self._tr(
                '二元分类模式：模型只判断好图/坏图，不判断坏的原因。'
                '两种模式使用各自独立的模型文件，切换后需训练或加载对应模型。'
            ))
        self.hint_label.setText(self._tr('滚轮缩放 | 拖拽移动'))
        
        # 更新GroupBox标题
        for child in self.centralWidget().findChildren(QGroupBox):
            if child.title() in ['📋 扫描参数', '📋 Scan Parameters']:
                child.setTitle('📋 ' + self._tr('扫描参数'))
            elif child.title() in ['🔬 特征值', '🔬 Features']:
                child.setTitle('🔬 ' + self._tr('特征值'))
            elif child.title() in ['📋 图像信息', '📋 Image Info']:
                child.setTitle('📋 ' + self._tr('图像信息'))
            elif child.title() in ['导航', 'Navigation']:
                child.setTitle(self._tr('导航'))
            elif child.title() in ['数据目录', 'Data Directory']:
                child.setTitle(self._tr('数据目录'))
            elif child.title().startswith('❌ 坏图片'):
                child.setTitle('❌ ' + self._tr('坏图片 - 具体问题'))
        
        # 更新按钮文本
        self.prev_btn.setText('◀ ' + self._tr('上一张'))
        if hasattr(self, 'notion_records_btn'):
            # 文案随当前图片的记录数变化；语言切换后按现有计数重建
            self._update_notion_records_hint()
        self.next_btn.setText(self._tr('下一张') + ' ▶')
        self.random_mode_btn.setText('🎲 ' + self._tr('随机浏览模式'))
        self.random_count_label.setText(self._tr('随机选择: 0/0'))
        self.jump_unlabeled_btn.setText('⏭ ' + self._tr('跳到第一张未标注'))
        self.jump_unlabeled_btn.setToolTip(
            self._tr('按浏览顺序找到第一张还没有标注的图片并跳转过去'))
        if hasattr(self, 'search_btn'):
            self.search_btn.setText('🔍 ' + self._tr('搜索图片'))
            self.search_btn.setToolTip(self._tr(
                '按文件名关键词和日期范围查找图片，双击结果直接跳转（Ctrl+F）'))
        self._update_uncertain_btn_text()
        self.uncertain_review_btn.setToolTip(
            self._tr('把所有标注为不确定的图片按浏览顺序调出来，'
                     '重新参考批注（再点一次退出）'))
        self.load_btn.setText('📂 ' + self._tr('加载数据'))
        self.title_label.setText('📊 ' + self._tr('图像分类'))
        self.good_btn.setText('✅ ' + self._tr('好图片'))
        self.useless_btn.setText('🚫 ' + self._tr('无用图像'))
        self.useless_btn.setToolTip(self._tr('无用图像提示'))
        self.uncertain_btn.setText('❓ ' + self._tr('不确定'))
        self.submit_btn.setText('📝 ' + self._tr('提交标注'))
        self.prediction_label.setText(self._tr('预测结果: 无'))
        self.stats_label.setText('📊 ' + self._tr('标注统计: 已标注 0 张'))
        self.delete_annotations_btn.setText(self._tr('删除标注统计'))
        self.organize_btn.setText('📂 ' + self._tr('按分类归档图片'))
        self.organize_hint_label.setText(self._tr(ORGANIZE_HINT_TEXT))
        self.arch_label.setText(self._tr(
            '模型后端' if getattr(self, 'binary_mode', False) else '模型架构'))
        self.arch_hint_label.setText(self._tr(ARCHITECTURE_HINT_TEXT))
        self._sync_binary_backend_ui()
        self.copy_bad_categories_btn.setText(self._tr('使用上次坏图片选项'))
        if hasattr(self, 'shortcut_hint_label'):
            self.shortcut_hint_label.setText(self._shortcut_hint_text())
        self.train_btn.setText(self._tr('训练模型'))
        self.predict_btn.setText(self._tr('预测'))
        self.auto_label_btn.setText(self._tr('自动标注'))
        self.report_btn.setText(self._tr('报告'))
        self.save_model_btn.setText(self._tr('保存模型'))
        self.load_model_btn.setText(self._tr('加载模型'))
        self.delete_model_btn.setText(self._tr('删除模型'))
        self.save_info_btn.setText('💾 ' + self._tr('保存信息'))
        
        # 更新坏图片按钮
        for btn in self.bad_buttons:
            text = self.bad_button_map[btn]
            btn.setText(self._tr(text))
        
        # 更新标签
        for child in self.centralWidget().findChildren(QLabel):
            if child.text() in ['仪器:', 'Instrument:']:
                child.setText(self._tr('仪器:'))
            elif child.text() in ['分子:', 'Molecule:']:
                child.setText(self._tr('分子:'))
            elif child.text() in ['金属:', 'Metal:']:
                child.setText(self._tr('金属:'))
            elif child.text() in ['图像:', 'Image:']:
                child.setText(self._tr('图像:'))
            elif child.text() == '语言':
                child.setText('🌐 ' + self._tr('语言') + ':')
        
        # 更新占位符
        self.instrument_edit.setPlaceholderText(self._tr('型号'))
        self.molecule_edit.setPlaceholderText(self._tr('分子'))
        for child in self.centralWidget().findChildren(QLabel):
            if child.text() in ['温度:', 'Temperature:']:
                child.setText(self._tr('温度:'))
        self.temperature_label.setText(
            self._tr('室温') if 'RT' in (self.current_image_file or '').upper()
            else self._tr('液氮（77K）')
        )
        
        # 更新统计
        self.update_stats()
    
    def _select_folder(self, line_edit):
        """选择文件夹"""
        folder = QFileDialog.getExistingDirectory(self, "选择文件夹")
        if folder:
            line_edit.setText(folder)
    
    def load_models(self):
        """启动时按当前分类模式加载已保存的模型"""
        if self.training_manager.has_model(binary=self.binary_mode):
            if self.training_manager.load_model(binary=self.binary_mode):
                self.statusBar().showMessage(
                    self._tr('已加载预训练模型') + self._loaded_model_note())
                self.predict_btn.setEnabled(True)

    def _loaded_model_note(self) -> str:
        """当前已加载模型的简短标注（架构 / 后端），让"加载了什么"可见。"""
        clf = self.training_manager.classifier
        if clf is None:
            return ''
        arch = (getattr(clf, 'model_architecture', None)
                or getattr(clf, 'architecture', None))
        if hasattr(clf, 'models') and getattr(clf, 'models', None):
            return f"（GBDT）"
        if arch:
            return f"（{Config.architecture_display_name(arch)}）"
        return ''
    
    def load_data(self):
        """加载数据"""
        if self.is_loading:
            return
        self.is_loading = True
        
        self.data_loader.image_dir = self.image_dir_edit.text()
        self.data_loader.json_dir = self.json_dir_edit.text()
        
        if not os.path.exists(self.data_loader.image_dir) or not os.path.exists(self.data_loader.json_dir):
            QMessageBox.warning(self, '错误 / Error', '请选择有效的文件夹路径 / Please select valid folder paths')
            self.is_loading = False
            return
        
        # build_image_json_mapping 内部会递归扫描，这里先建好映射
        self.data_loader.build_image_json_mapping()

        # 浏览序列含已归档图片（good/、bad/<类别>/），否则归档后大部分
        # 图片会从界面消失、想改分类都找不到它们。
        self.image_files = [name for name, _path in self.data_loader.iter_image_files()]
        self.unarchived_files = self.data_loader.load_image_file_list()

        if not self.image_files:
            QMessageBox.warning(self, '警告 / Warning', '未找到图像文件 / No image files found')
            self.is_loading = False
            return

        mapping_stats = self.data_loader.get_mapping_statistics()
        
        self.current_index = 0
        
        # 重置视图
        self.image_label.reset_view()
        
        # 使用QTimer延迟加载
        QTimer.singleShot(100, self._delayed_load)
        
        archived = len(self.image_files) - len(self.unarchived_files)
        message = (f'{self._tr("已加载图像")}: {len(self.image_files)}, '
                   f'{self._tr("匹配率")}: {mapping_stats["match_rate"]:.1%}')
        if archived:
            message += (f', {self._tr("其中已归档")} {archived} '
                        f'{self._tr("张")}')
        self.statusBar().showMessage(message)
        self.update_stats()
    
    def _delayed_load(self):
        """延迟加载当前图像"""
        self.load_current_image()
        self.is_loading = False
    
    # 文件名中的金属表面：元素符号 + 米勒指数，如 Au111 / Au(111) / Cu-110 / Ag_111
    METAL_SURFACE_PATTERN = re.compile(
        r'(?P<element>Au|Ag|Cu)[\s\-_]?\(?(?P<face>\d{3})\)?',
        re.IGNORECASE
    )
    # 英文全称写法：gold111 / silver(100) / copper-110
    METAL_WORD_PATTERN = re.compile(
        r'(?P<element>gold|silver|copper)[\s\-_]?\(?(?P<face>\d{3})\)?',
        re.IGNORECASE
    )
    METAL_WORD_MAP = {'gold': 'Au', 'silver': 'Ag', 'copper': 'Cu'}

    def extract_metal_from_filename(self, filename: str) -> str:
        """从文件名中提取完整的金属表面信息，如 Au(111)、Ag(111)、Cu(110)。

        优先匹配“元素 + 晶面指数”，保证读到 Au(111) 而不是提前在 Au 处结束；
        文件名中确实没有晶面信息时，才退化为只返回元素符号。
        """
        if not filename:
            return ''

        # 1) 元素符号/英文全称 + 晶面指数（从左到右取第一个，优先取表面最完整的写法）
        for pattern in (self.METAL_SURFACE_PATTERN, self.METAL_WORD_PATTERN):
            match = pattern.search(filename)
            if match:
                element = match.group('element')
                element = self.METAL_WORD_MAP.get(element.lower()) or element.capitalize()
                return f"{element}({match.group('face')})"

        # 2) 只有元素、没有晶面信息
        for element in ('Au', 'Ag', 'Cu'):
            if re.search(element, filename, re.IGNORECASE):
                return element

        filename_lower = filename.lower()
        if 'gold' in filename_lower:
            return 'Au'
        elif 'silver' in filename_lower:
            return 'Ag'
        elif 'copper' in filename_lower:
            return 'Cu'

        return ''
    
    def manual_metal_input(self):
        """手动输入金属表面"""
        dialog = QDialog(self)
        dialog.setWindowTitle(self._tr('手动输入金属表面'))
        dialog.setModal(True)
        dialog.setGeometry(300, 300, 300, 150)
        
        layout = QVBoxLayout()
        layout.addWidget(QLabel(self._tr('请输入金属表面:')))
        
        combo = QComboBox()
        combo.addItems([
            'Au(111)', 'Au(100)', 'Au(110)',
            'Ag(111)', 'Ag(100)', 'Ag(110)',
            'Cu(111)', 'Cu(110)', 'Cu(100)',
            self._tr('其他')
        ])
        layout.addWidget(combo)
        
        other_edit = QLineEdit()
        other_edit.setPlaceholderText(self._tr('如果选择"其他"，请在这里输入'))
        other_edit.setVisible(False)
        layout.addWidget(other_edit)
        
        def on_combo_change(index):
            other_edit.setVisible(combo.currentText() == self._tr('其他'))
        
        combo.currentIndexChanged.connect(on_combo_change)
        
        btn_layout = QHBoxLayout()
        ok_btn = QPushButton(self._tr('确定'))
        cancel_btn = QPushButton(self._tr('取消'))
        btn_layout.addWidget(ok_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)
        
        dialog.setLayout(layout)
        
        def on_ok():
            if combo.currentText() == self._tr('其他'):
                metal = other_edit.text().strip()
                if not metal:
                    QMessageBox.warning(dialog, '警告 / Warning', self._tr('请输入金属名称'))
                    return
            else:
                metal = combo.currentText()
            self.metal_edit.setText(metal)
            self.current_metal = metal
            dialog.accept()
        
        ok_btn.clicked.connect(on_ok)
        cancel_btn.clicked.connect(dialog.reject)
        
        dialog.exec_()
    
    def save_image_info(self):
        """保存当前图片的信息"""
        if not self.current_image_file:
            QMessageBox.warning(self, '警告 / Warning', self._tr('请先加载图片'))
            return
        
        instrument = self.instrument_edit.text().strip()
        molecule = self.molecule_edit.text().strip()
        metal = self.metal_edit.text().strip()
        
        if not instrument and not molecule and not metal:
            QMessageBox.warning(self, '警告 / Warning', self._tr('请至少填写一项信息'))
            return
        
        ann = self.annotation_manager.get_annotation(self.current_image_file)
        if ann:
            ann['instrument'] = instrument
            ann['molecule'] = molecule
            ann['metal'] = metal
            self.annotation_manager.save_annotation(self.current_image_file, ann.get('label', ''), ann.get('bad_categories', []))
        else:
            annotation = {
                'image': self.current_image_file,
                'label': '未分类',
                'bad_categories': [],
                'instrument': instrument,
                'molecule': molecule,
                'metal': metal,
                'timestamp': datetime.now().isoformat(),
                'annotator': 'user'
            }
            self.annotation_manager.save_annotation(self.current_image_file, '未分类', [])
            self.annotation_manager.annotations[self.current_image_file] = annotation
        
        self.statusBar().showMessage(f'✅ {self._tr("信息已保存")}: {instrument}, {molecule}, {metal}')
    
    def toggle_random_mode(self, checked: bool):
        """切换随机模式"""
        if checked and self.uncertain_mode:
            # 与不确定浏览互斥：先恢复完整列表（内部同步退出不确定浏览）
            self._exit_uncertain_review()
        if checked:
            self.random_mode = True
            # 只在"尚未归档"的图片里挑：已归档的图已经确定过分类，
            # 再翻出来会让随机标注失去意义。
            all_images = (list(self.unarchived_files) if self.unarchived_files
                          else self.data_loader.load_image_file_list())
            self.random_selection = [
                image for image in all_images
                if image not in self.annotation_manager.annotations
            ]
            random.shuffle(self.random_selection)
            if self.random_selection:
                self.random_count_label.setText(self._tr('随机选择: ') + f'{len(self.random_selection)} {self._tr("张")}')
                self.image_files = list(self.random_selection)
                self.current_index = 0
                self.load_current_image()
                self.statusBar().showMessage(
                    f'{self._tr("随机模式")}: {len(self.random_selection)} '
                    f'{self._tr("张图片")}'
                )
            else:
                self.random_mode_btn.setChecked(False)
                self.random_mode = False
                QMessageBox.information(self, '提示 / Hint', self._tr('没有未标注的图片'))
        else:
            self.random_mode = False
            self.random_count_label.setText(self._tr('随机选择: 0/0'))
            self.image_files = [name for name, _p in self.data_loader.iter_image_files()]
            self.current_index = 0
            self.load_current_image()
            self.statusBar().showMessage(self._tr('退出随机模式'))
    
    def load_random_selection(self):
        """加载随机选择的图片列表"""
        selection_file = os.path.join(Config.DATA_DIR, 'random_selection.json')
        if os.path.exists(selection_file):
            try:
                with open(selection_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.random_selection = [item['image'] for item in data['images']]
            except Exception as e:
                print(f"加载随机选择列表错误: {e}")
                self.random_selection = []
        else:
            self.random_selection = []
    
    def _filename_label_text(self) -> str:
        """文件名栏文本：有图时只显示文件名，不能带"无/None"——
        英文模式下 'Current File: None 2023xxx.png' 会让人以为没加载。"""
        if self.current_image_file:
            return f'📄 {self._tr("当前文件")}: {self.current_image_file}'
        return f'📄 {self._tr("当前文件: 无")}'

    def _display_label(self, name: str) -> str:
        """标注类别按语言翻译显示。

        类别名是**数据值**（统一存中文），这里只翻译展示文案，不改数据。
        `_tr` 对未登记的标签原样返回，所以自定义类别也安全。
        """
        return self._tr(name) if name else name

    def load_current_image(self):
        """加载当前图像"""
        if not self.image_files or self.current_index >= len(self.image_files):
            return
        
        self.current_image_file = self.image_files[self.current_index]
        # 图片可能已归档到 good/ 或 bad/<类别>/，必须用 find_image_path 解析；
        # 硬拼 image_dir/文件名 会导致归档图片读不到、比例尺失效。
        image_path = (self.data_loader.find_image_path(self.current_image_file)
                      or os.path.join(self.data_loader.image_dir,
                                      self.current_image_file))
        
        self.filename_label.setText(self._filename_label_text())
        self.temperature_label.setText(
            self._tr('室温') if 'RT' in self.current_image_file.upper()
            else self._tr('液氮（77K）')
        )
        
        # 自动提取金属表面信息
        metal = self.extract_metal_from_filename(self.current_image_file)
        if metal:
            self.metal_edit.setText(metal)
            self.current_metal = metal
            self.metal_edit.setStyleSheet("background-color: #e8f5e9; font-size: 14px; padding: 6px;")
        else:
            self.metal_edit.setText('')
            self.current_metal = ''
            self.metal_edit.setStyleSheet("background-color: #fff3e0; font-size: 14px; padding: 6px;")
        
        # 加载已保存的信息
        ann = self.annotation_manager.get_annotation(self.current_image_file)
        if ann:
            if ann.get('instrument'):
                self.instrument_edit.setText(ann.get('instrument'))
            if ann.get('molecule'):
                self.molecule_edit.setText(ann.get('molecule'))
            if ann.get('metal'):
                self.metal_edit.setText(ann.get('metal'))
                self.current_metal = ann.get('metal')
        
        # 获取Label尺寸
        label_size = min(self.image_label.width(), self.image_label.height()) - 10
        
        if label_size <= 0:
            label_size = 450
        
        try:
            # 使用PIL绘制比例尺
            pil_image = self.scale_bar_drawer.draw_scale_bar(
                image_path,
                display_width=label_size,
                display_height=label_size
            )
            
            if pil_image is not None:
                pil_image = pil_image.convert('RGB')
                data = pil_image.tobytes('raw', 'RGB')
                qimage = QImage(data, pil_image.width, pil_image.height, QImage.Format_RGB888)
                pixmap = QPixmap.fromImage(qimage)
                
                # 使用自定义ImageLabel设置图像
                self.image_label.set_original_pixmap(pixmap)
            else:
                pixmap = QPixmap(image_path)
                if not pixmap.isNull():
                    self.image_label.set_original_pixmap(pixmap)
                else:
                    self.image_label.setText('❌ ' + self._tr('无法加载图像'))
                    self.image_label.setAlignment(Qt.AlignCenter)
                    self.image_label.original_pixmap = None
                    
        except Exception as e:
            print(f"加载图像错误: {e}")
            try:
                pixmap = QPixmap(image_path)
                if not pixmap.isNull():
                    self.image_label.set_original_pixmap(pixmap)
                else:
                    self.image_label.setText('❌ ' + self._tr('无法加载图像'))
                    self.image_label.setAlignment(Qt.AlignCenter)
                    self.image_label.original_pixmap = None
            except Exception as e2:
                self.image_label.setText(f'❌ {self._tr("加载错误")}: {str(e2)}')
                self.image_label.setAlignment(Qt.AlignCenter)
                self.image_label.original_pixmap = None
        
        # 加载JSON
        json_file = self.data_loader.find_matching_json(self.current_image_file)
        if json_file:
            json_data = self.data_loader.load_json_data(json_file)
            self.current_json_data = json_data
            self.display_json_info(json_data)
            self.display_features(json_data)
        else:
            self.info_text.setText('⚠️ ' + self._tr('未找到对应的JSON文件'))
            self.feature_text.setText('⚠️ ' + self._tr('无特征数据'))
        
        # 更新索引显示
        if self.random_mode:
            mode_text = " 🎲"
        elif self.uncertain_mode:
            mode_text = " ❓"
        else:
            mode_text = ""
        self.index_label.setText(f'{self.current_index + 1}/{len(self.image_files)}{mode_text}')
        
        # 检查是否已标注
        if ann:
            label = ann.get("label", self._tr('未知'))
            bad_cats = ann.get("bad_categories", [])
            if bad_cats:
                display_text = (f'✅ {self._tr("已标注")}: '
                                f'{self._display_label(label)} '
                                f'({", ".join(self._display_label(c) for c in bad_cats)})')
            else:
                display_text = (f'✅ {self._tr("已标注")}: '
                                f'{self._display_label(label)}')
            self.prediction_label.setText(display_text)
            self._restore_annotation_state(ann)
        else:
            self.prediction_label.setText('⬜ ' + self._tr('未标注'))
            self._clear_annotation_state()

        # 实验记录按钮：显示当前图片日期前 3 天内的记录条数
        self._update_notion_records_hint()
    
    def _restore_annotation_state(self, annotation):
        """恢复之前的标注状态"""
        self.bad_group.setEnabled(True)
        self.good_btn.setChecked(False)
        self.useless_btn.setChecked(False)
        self.uncertain_btn.setChecked(False)
        for btn in self.bad_buttons:
            btn.setEnabled(True)
            btn.setChecked(False)
            btn.setText(self._tr(self.bad_button_map[btn]))
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #FFEBEE;
                    padding: 8px 12px;
                    border-radius: 4px;
                    font-size: 13px;
                }
                QPushButton:hover {
                    background-color: #FFCDD2;
                }
                QPushButton:checked {
                    background-color: #FF6B6B;
                    color: white;
                    font-weight: bold;
                }
            """)
        
        label = annotation.get("label", "")
        if label == "好图片":
            self.good_btn.setChecked(True)
        elif label == AnnotationManager.USELESS_LABEL:
            self.useless_btn.setChecked(True)
        elif label == "不确定":
            self.uncertain_btn.setChecked(True)
        elif label != "未分类":
            bad_cats = annotation.get("bad_categories", [])
            for btn in self.bad_buttons:
                if self.bad_button_map[btn] in bad_cats:
                    btn.setChecked(True)
                    btn.setText(self._tr(self.bad_button_map[btn]))
                    btn.setStyleSheet("""
                        QPushButton {
                            background-color: #FF6B6B;
                            color: white;
                            font-weight: bold;
                            padding: 8px 12px;
                            border-radius: 4px;
                            font-size: 13px;
                        }
                        QPushButton:checked {
                            background-color: #FF6B6B;
                            color: white;
                            font-weight: bold;
                        }
                    """)
    
    def _clear_annotation_state(self):
        """清空标注状态"""
        self.bad_group.setEnabled(True)
        self.good_btn.setChecked(False)
        self.useless_btn.setChecked(False)
        self.uncertain_btn.setChecked(False)
        for btn in self.bad_buttons:
            btn.setEnabled(True)
            btn.setChecked(False)
            btn.setText(self._tr(self.bad_button_map[btn]))
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #FFEBEE;
                    padding: 8px 12px;
                    border-radius: 4px;
                    font-size: 13px;
                }
                QPushButton:hover {
                    background-color: #FFCDD2;
                }
                QPushButton:checked {
                    background-color: #FF6B6B;
                    color: white;
                    font-weight: bold;
                }
            """)
    
    def display_json_info(self, json_data):
        """显示JSON信息"""
        if not json_data:
            return
        
        params = json_data.get('parameters', {})
        
        rec_date = params.get('REC_DATE', 'N/A')
        rec_time = params.get('REC_TIME', 'N/A')
        scan_pixels = params.get('SCAN_PIXELS', 'N/A')
        
        info_text = f"📅 {rec_date}  🕐 {rec_time}  📐 {scan_pixels}"
        self.info_text.setText(info_text)
    
    def display_features(self, json_data):
        """显示特征"""
        if not json_data:
            return
        
        from utils.feature_extractor import FeatureExtractor
        extractor = FeatureExtractor()
        features = extractor.extract_features(
            json_data,
            self.data_loader.find_image_path(self.current_image_file)
            or os.path.join(self.data_loader.image_dir, self.current_image_file)
        )
        
        if features is not None:
            feature_names = extractor.get_feature_names()
            
            feature_units = {
                'scan_pixels': 'pixels',
                'scan_range_x': 'm',
                'scan_range_y': 'm',
                'bias': 'V',
                'rec_temp': 'K',
                'acq_time': 's',
                'set_point_current': 'A',
                'blur_scale_relief': 'x'
            }

            display_names = {
                'scan_range_x': 'scan range x',
                'scan_range_y': 'scan range y',
                'set_point_current': 'set point current',
                'blur_scale_relief': 'blur scale relief (<10nm 放宽倍数)',
            }

            hidden_features = {
                'molecular_contour_scope_eligible',
            }

            hidden_features.update({
                'rec_temp',
                'image_std',
                'image_range',
                'image_entropy',
                'shape_complexity',
                'blur_score',
                'blur_scale_expected',
                'clear_region_median',
                'clear_region_min',
                'row_break_score',
                'column_break_score',
                'dark_stripe_repeatability',
                'non_blue_line_repeatability',
                'black_stripe_row_ratio',
                'jump_row_ratio',
                'row_median_jump_max',
                'stripe_autocorr_peak',
                'molecular_contour_scope_eligible',
            })
            
            feature_text = ""
            for i, name in enumerate(feature_names):
                if name in hidden_features or name.startswith('shape_pixel_'):
                    continue

                unit = feature_units.get(name, '')
                value = features[i]
                
                if abs(value) >= 1e6:
                    value_str = f"{value:.3e}"
                elif abs(value) >= 1:
                    value_str = f"{value:.4f}"
                elif abs(value) >= 1e-3:
                    value_str = f"{value:.4f}"
                else:
                    value_str = f"{value:.3e}"
                
                if unit:
                    display_name = display_names.get(name, name)
                    feature_text += f"{display_name}: {value_str} {unit}\n"
                else:
                    display_name = display_names.get(name, name)
                    feature_text += f"{display_name}: {value_str}\n"
            
            self.feature_text.setText(feature_text.rstrip())
        else:
            self.feature_text.setText("⚠️ " + self._tr('特征提取失败'))
    
    def open_image_search(self):
        """搜索图片（文件名 + 日期范围），双击结果直接跳转。

        跳转后浏览列表 = 搜索结果，可以直接顺着结果上一张/下一张地翻；
        想回到全量浏览，重新点一次随机模式开关或重启即可。
        """
        if self.random_mode:
            # setChecked(False) 触发 toggle_random_mode，恢复完整列表
            self.random_mode_btn.setChecked(False)
        if self.uncertain_mode:
            self._exit_uncertain_review()

        from views.widgets.image_search_dialog import ImageSearchDialog
        dialog = ImageSearchDialog(
            self.image_files, self.annotation_manager, self
        )
        if dialog.exec_() != QDialog.Accepted or not dialog.selected_image:
            return

        results = list(dialog.results)
        selected = dialog.selected_image
        self.image_files = results if selected in results else [selected]
        self.current_index = self.image_files.index(selected)
        self.image_label.reset_view()
        self.load_current_image()
        self.statusBar().showMessage(
            f'{self._tr("搜索结果")}: {len(self.image_files)} {self._tr("张")}'
        )

    def open_label_browser(self):
        """按标签浏览：勾选标签（模糊/噪音/组合等），只看命中图片。

        与 open_image_search 相同的跳转模式：结果列表回填主窗口
        浏览列表，双击的图直接打开，可顺着结果上一张/下一张翻。
        数据来自全部已标注图片（标注内存库），与当前浏览范围无关。
        """
        if self.random_mode:
            self.random_mode_btn.setChecked(False)
        if self.uncertain_mode:
            self._exit_uncertain_review()

        from views.widgets.label_browser_dialog import LabelBrowserDialog
        dialog = LabelBrowserDialog(self.annotation_manager, self)
        if dialog.exec_() != QDialog.Accepted or not dialog.selected_image:
            return

        results = list(dialog.results)
        selected = dialog.selected_image
        self.image_files = results if selected in results else [selected]
        self.current_index = self.image_files.index(selected)
        self.image_label.reset_view()
        self.load_current_image()
        self.statusBar().showMessage(
            f'{self._tr("标签筛选结果")}: {len(self.image_files)} '
            f'{self._tr("张")}'
        )

    # ------------------------------------------------------------------
    # Notion 实验记录（懒加载；目录不存在时按钮保持禁用，不影响主流程）
    # ------------------------------------------------------------------
    def _get_notion_store(self):
        """实验记录索引（首次访问时读一遍 notion csv，约 0.1s）。"""
        if getattr(self, '_notion_store', None) is None:
            csv_dir = Config.notion_csv_dir()
            if not csv_dir:
                return None
            from utils.notion_records import NotionRecordStore
            self._notion_store = NotionRecordStore(csv_dir)
        return self._notion_store

    def _update_notion_records_hint(self):
        """按钮文案 = 当前图片日期前 3 天的记录条数；失败静默。"""
        btn = getattr(self, 'notion_records_btn', None)
        if btn is None:
            return
        count = 0
        store = None
        try:
            store = self._get_notion_store()
            if store is not None and self.current_image_file:
                count = store.count_in_window(self.current_image_file)
        except Exception as error:
            print(f'[实验记录] 统计失败: {error}')
            store = None

        if count:
            btn.setText(
                f'📜 {self._tr("实验记录")}: {count} {self._tr("条")}'
            )
            btn.setEnabled(True)
        else:
            tip = (self._tr('未找到实验记录目录（notion csv）')
                   if store is None else
                   self._tr('当前图片日期前 3 天内没有实验记录'))
            btn.setText(f'📜 {self._tr("实验记录")}')
            btn.setEnabled(False)
            btn.setToolTip(tip)

    def open_notion_records(self):
        """弹出当前图片前 3 天的实验操作记录窗口。"""
        store = self._get_notion_store()
        if store is None:
            QMessageBox.information(
                self, self._tr('提示'),
                self._tr('未找到实验记录目录（notion csv）')
            )
            return
        from views.widgets.notion_records_dialog import NotionRecordsDialog
        records, image_date = store.records_in_window(
            self.current_image_file or '')
        NotionRecordsDialog(
            self.current_image_file or '', records, image_date, self
        ).exec_()

    def prev_image(self):
        """上一张"""
        if self.current_index > 0:
            self.current_index -= 1
            self.image_label.reset_view()
            self.load_current_image()
    
    def next_image(self):
        """下一张"""
        if self.current_index < len(self.image_files) - 1:
            self.current_index += 1
            self.image_label.reset_view()
            self.load_current_image()
        elif self.random_mode:
            self.random_mode_btn.setChecked(False)
            QMessageBox.information(self, '提示 / Hint', self._tr('随机模式中的未标注图片已处理完毕'))
        elif self.uncertain_mode:
            self.statusBar().showMessage(
                self._tr('已到最后一张不确定图片'))

    def jump_to_first_unlabeled(self):
        """跳到当前浏览顺序中第一张未标注的图片。

        例：已标注前 100 张 → 点击后直接跳到第 101 张。
        从当前位置向后找；若后面都标注过了，则回头从头找，保证
        只要还有未标注图片就一定跳得过去。
        """
        if not self.image_files:
            QMessageBox.information(self, '提示 / Hint',
                                    self._tr('请先加载数据'))
            return

        annotated = self.annotation_manager.annotations

        def is_unlabeled(name):
            """未标注 = 没有标注记录，或标注内容为空/未分类。"""
            ann = annotated.get(name)
            if not ann:
                return True
            label = (ann.get('label') or '').strip()
            return label in ('', '未分类')

        total = len(self.image_files)
        # 先找当前位置之后（含当前张），再回头找当前位置之前
        order = list(range(self.current_index, total)) + \
            list(range(0, self.current_index))
        target = next((i for i in order if is_unlabeled(self.image_files[i])),
                      None)

        if target is None:
            QMessageBox.information(
                self, '提示 / Hint',
                self._tr('全部图片都已标注完成，没有未标注的图片了'))
            return

        already = self.current_index == target
        self.current_index = target
        self.image_label.reset_view()
        self.load_current_image()
        if already:
            self.statusBar().showMessage(
                f'当前已是第一张未标注图片（第 {target + 1}/{total} 张）'
                f' / Already the first unlabeled image '
                f'({target + 1}/{total})')
        else:
            self.statusBar().showMessage(
                f'已跳到第一张未标注图片: {self.image_files[target]}'
                f'（第 {target + 1}/{total} 张）'
                f' / Jumped to first unlabeled: {self.image_files[target]} '
                f'({target + 1}/{total})')

    def on_uncertain_review_clicked(self, checked: bool):
        """「按序浏览所有不确定图片」按钮：选中=进入，取消=退出。"""
        if checked:
            self._enter_uncertain_review()
        else:
            self._exit_uncertain_review()

    def collect_uncertain_images(self):
        """按浏览顺序收集所有标注为「不确定」的图片（含已归档）。

        口径与统计一致：AnnotationManager.label_kind == 'uncertain'。
        """
        full_list = [name for name, _p in self.data_loader.iter_image_files()]
        anns = self.annotation_manager.annotations
        return [name for name in full_list
                if AnnotationManager.label_kind(anns.get(name)) == 'uncertain']

    def _enter_uncertain_review(self):
        """进入不确定浏览模式：浏览列表换成不确定子集（保持原顺序）。"""
        if self.random_mode:
            # 两种模式共用 image_files，互斥；
            # setChecked(False) 会同步触发 toggle_random_mode(False) 恢复完整列表
            self.random_mode_btn.setChecked(False)
        self.uncertain_list = self.collect_uncertain_images()
        if not self.uncertain_list:
            self.uncertain_review_btn.setChecked(False)
            QMessageBox.information(self, '提示 / Hint',
                                    self._tr('没有标注为不确定的图片'))
            return
        self.uncertain_mode = True
        self.image_files = list(self.uncertain_list)
        self.current_index = 0
        self._update_uncertain_btn_text()
        self.image_label.reset_view()
        self.load_current_image()
        summary = (f'{self._tr("不确定浏览")}: {len(self.uncertain_list)} '
                   f'{self._tr("张")}')
        # 中文用全角逗号，英文用半角（'张' 在英文里翻译为空串+images 拼接）
        summary += '，' if self.language != 'en' else ', '
        summary += self._tr('按顺序重新批注')
        self.statusBar().showMessage(summary)

    def _exit_uncertain_review(self, message=None):
        """退出不确定浏览模式，恢复完整浏览列表。"""
        self.uncertain_mode = False
        self.uncertain_list = []
        # 程序设值不触发 clicked，不会递归回本方法
        self.uncertain_review_btn.setChecked(False)
        self._update_uncertain_btn_text()
        self.image_files = [name for name, _p
                            in self.data_loader.iter_image_files()]
        self.current_index = 0
        self.image_label.reset_view()
        self.load_current_image()
        self.statusBar().showMessage(
            message or '已退出不确定浏览模式 / Exited uncertain review mode')

    def _update_uncertain_btn_text(self):
        """按模式状态刷新按钮文本（激活时显示剩余张数）。"""
        if self.uncertain_mode:
            self.uncertain_review_btn.setText(
                '🚪 ' + self._tr('退出不确定浏览')
                + f'（{len(self.uncertain_list)}）')
        else:
            self.uncertain_review_btn.setText(
                '❓ ' + self._tr('按序浏览所有不确定图片'))

    def _advance_uncertain_review(self, image_file, train_label):
        """不确定浏览模式下标注提交后的跳转：
        - 改判为好/坏 → 移出队列，停在下一张不确定；队列空则退出并汇总
        - 仍标「不确定」→ 保留在队列，走普通下一张
        """
        if train_label == '不确定' or image_file not in self.image_files:
            self.next_image()
            return
        self.image_files.remove(image_file)
        self.uncertain_list = list(self.image_files)
        self._update_uncertain_btn_text()
        if not self.image_files:
            done_text = self._tr('全部不确定图片已重新批注完毕')
            self._exit_uncertain_review(message='🎉 ' + done_text)
            QMessageBox.information(self, '提示 / Hint', done_text)
            return
        self.current_index = min(self.current_index, len(self.image_files) - 1)
        self.image_label.reset_view()
        self.load_current_image()
        self.statusBar().showMessage(
            f'已重新批注，剩余 {len(self.uncertain_list)} 张不确定'
            f' / Re-annotated, {len(self.uncertain_list)} uncertain left')

    def _annotate_image(self, label):
        """标注图像"""
        if not self.image_files or not self.current_image_file:
            return
        
        image_file = self.current_image_file
        selected_bad = []
        
        if label == '坏图片':
            for btn in self.bad_buttons:
                if btn.isChecked():
                    selected_bad.append(self.bad_button_map[btn])
            if not selected_bad:
                QMessageBox.warning(self, '警告 / Warning', '⚠️ ' + self._tr('请选择坏图片的具体问题'))
                return
            self.last_bad_categories = list(selected_bad)
            label = f'坏图片: {", ".join(selected_bad)}'
        
        # 简化标签用于训练
        if label.startswith('好图片'):
            train_label = '好图片'
            bad_categories = []
        elif label.startswith(AnnotationManager.USELESS_LABEL):
            # 无用图像：不具有评判价值的图像。独立主分类，
            # 不是坏图（bad_categories 恒空），也不进训练集。
            train_label = AnnotationManager.USELESS_LABEL
            bad_categories = []
        elif label.startswith('不确定'):
            train_label = '不确定'
            bad_categories = []
        else:
            train_label = label.split(': ')[1].split(',')[0] if ': ' in label else '其他问题'
            bad_categories = selected_bad or [train_label]
        
        # 获取当前填写的仪器、分子、金属信息
        instrument = self.instrument_edit.text().strip()
        molecule = self.molecule_edit.text().strip()
        metal = self.metal_edit.text().strip()
        
        # 保存标注
        self.annotation_manager.save_annotation(image_file, train_label, bad_categories)
        
        # 更新标注中的附加信息
        ann = self.annotation_manager.get_annotation(image_file)
        if ann:
            ann['instrument'] = instrument
            ann['molecule'] = molecule
            ann['metal'] = metal
            self.annotation_manager.save_annotation(image_file, train_label, bad_categories)
        
        # 更新显示
        if bad_categories:
            display_text = (f'✅ {self._tr("已标注")}: {self._display_label(train_label)} '
                            f'({", ".join(self._display_label(c) for c in bad_categories)})')
        else:
            display_text = (f'✅ {self._tr("已标注")}: '
                            f'{self._display_label(train_label)}')
        self.prediction_label.setText(display_text)
        self.update_stats()

        # 不确定浏览模式：重新批注后把图片移出队列并跳到下一张不确定
        if self.uncertain_mode:
            QTimer.singleShot(
                300, lambda: self._advance_uncertain_review(
                    image_file, train_label))
            return

        # 自动跳转到下一张
        QTimer.singleShot(300, self.next_image)

    def _select_bad_category(self, button):
        """选择坏图片问题时取消其他主分类"""
        button.setEnabled(True)
        self._update_bad_button_style(button)
        if button.isChecked():
            self.good_btn.setChecked(False)
            self.useless_btn.setChecked(False)
            self.uncertain_btn.setChecked(False)

    def _update_bad_button_style(self, button):
        """根据坏图片问题的选中状态更新颜色"""
        if button.isChecked():
            button.setStyleSheet("""
                QPushButton {
                    background-color: #FF6B6B;
                    color: white;
                    font-weight: bold;
                    padding: 8px 12px;
                    border-radius: 4px;
                    font-size: 13px;
                }
                QPushButton:hover {
                    background-color: #FF5252;
                }
            """)
        else:
            button.setStyleSheet("""
                QPushButton {
                    background-color: #FFEBEE;
                    padding: 8px 12px;
                    border-radius: 4px;
                    font-size: 13px;
                    text-align: left;
                }
                QPushButton:hover {
                    background-color: #FFCDD2;
                }
                QPushButton:checked {
                    background-color: #FF6B6B;
                    color: white;
                    font-weight: bold;
                }
            """)

    def apply_last_bad_categories(self):
        """将上一次提交的坏图片问题应用到当前图片"""
        if not self.last_bad_categories:
            QMessageBox.information(self, '提示 / Hint', self._tr('暂无上次坏图片选项'))
            return

        self.good_btn.setChecked(False)
        self.useless_btn.setChecked(False)
        self.uncertain_btn.setChecked(False)
        last_categories = set(self.last_bad_categories)
        for button in self.bad_buttons:
            button.setChecked(self.bad_button_map[button] in last_categories)
            self._update_bad_button_style(button)
    
    # ------------------------------------------------------------------
    # 键盘 / 数字小键盘快捷判断
    # ------------------------------------------------------------------
    def _shortcut_hint_text(self):
        """生成快捷键说明文本（数字与问题名称对应关系随配置变化）"""
        pairs = '，'.join(
            f'{3 + i}={zh_name}'
            for i, (zh_name, _en) in enumerate(Config.BAD_IMAGE_CATEGORIES))
        if self.language == 'en':
            pairs = ', '.join(
                f'{3 + i}={self._tr(zh_name)}'
                for i, (zh_name, _en) in enumerate(Config.BAD_IMAGE_CATEGORIES))
            return (f'⌨ Shortcuts: 1=Good, 2=Uncertain, 9=Useless, {pairs}, '
                    f'0=Use previous bad options, Enter=Submit\n'
                    f'Arrow keys: ← Previous, → Next, '
                    f'↑ First unlabeled, ↓ Random mode')
        return (f'⌨ 键盘快捷判断：1=好图片，2=不确定，9=无用图像，{pairs}，'
                f'0=使用上次坏图片选项，Enter=提交标注\n'
                f'方向键：← 上一张，→ 下一张，↑ 跳到第一张未标注，'
                f'↓ 随机浏览模式')

    def setup_annotation_shortcuts(self):
        """安装标注快捷键（主键盘与小键盘均可用）。

        1 = 好图片，2 = 不确定，9 = 无用图像，3~8 = 6 个坏图片问题（按
        Config.BAD_IMAGE_CATEGORIES 登记顺序），0 = 使用上次坏图片选项，
        Enter / 小键盘 Enter = 提交标注。

        方向键（主键盘与小键盘均可）：← 上一张，→ 下一张，
        ↑ 跳到第一张未标注，↓ 切换随机浏览模式。

        用 ApplicationShortcut 让快捷键在窗口任意位置（包括图片区）都
        生效；焦点落在文本输入框时自动放行，保证正常输入。

        所有序列全局去重——同一序列挂在两个 action 上会被 Qt 判为
        Ambiguous shortcut overload 而导致两者都失效。
        """
        self._shortcut_actions = []
        #: 数字键 → 坏图片问题（3 起）
        self._digit_bad_map = {
            str(3 + i): zh_name
            for i, (zh_name, _en) in enumerate(Config.BAD_IMAGE_CATEGORIES)
        }

        # (主键盘序列, 小键盘序列, 处理函数)
        # 注意：Return / Enter 是**同一个物理键**的两种写法，必须放在同一条
        # action 里；拆成两条会各自注册 Num+Enter，Qt 判定
        # "Ambiguous shortcut overload" 后两个都不触发（小键盘回车失效）。
        binding = [
            ('1', 'Num+1', self._hotkey_good),
            ('2', 'Num+2', self._hotkey_uncertain),
            # 9 = 无用图像：与 3~8 的坏图问题数字段相邻但不冲突
            ('9', 'Num+9', self._hotkey_useless),
            ('0', 'Num+0', self._hotkey_last_bad),
            (('Return', 'Enter'), 'Num+Enter', self._hotkey_submit),
            # 方向键：Qt 里小键盘方向键与主键盘同名，两种写法都注册更稳
            ('Left', 'Num+Left', self._hotkey_prev),
            ('Right', 'Num+Right', self._hotkey_next),
            ('Up', 'Num+Up', self._hotkey_jump_unlabeled),
            ('Down', 'Num+Down', self._hotkey_toggle_random),
        ]
        binding += [(digit, 'Num+' + digit, self._make_hotkey_bad(zh))
                    for digit, zh in self._digit_bad_map.items()]

        used_sequences = set()   # 全局去重：同一序列只允许挂一个 action
        for key, num_key, handler in binding:
            action = QAction(self)
            keys = key if isinstance(key, (tuple, list)) else [key]
            candidates = list(keys)
            if num_key:
                candidates.append(num_key)
            sequences = []
            for candidate in candidates:
                seq = QKeySequence(candidate)
                if seq.isEmpty():
                    continue
                sig = seq.toString()
                if sig in used_sequences:
                    continue
                used_sequences.add(sig)
                sequences.append(seq)
            if not sequences:
                continue
            action.setShortcuts(sequences)
            action.setShortcutContext(Qt.ApplicationShortcut)
            action.triggered.connect(handler)
            self.addAction(action)
            self._shortcut_actions.append(action)

    @staticmethod
    def _focus_is_text_input():
        """当前焦点是否在文本输入控件里（是则快捷键让路）"""
        widget = QApplication.focusWidget()
        if widget is None:
            return False
        # QLineEdit / QTextEdit / QPlainTextEdit / QComboBox 可编辑态
        return isinstance(widget, (QLineEdit, QAbstractSpinBox)) or \
            widget.inherits('QTextEdit') or widget.inherits('QPlainTextEdit') or \
            widget.inherits('QComboBox')

    def _make_hotkey_bad(self, zh_name):
        """生成某个坏图片问题的快捷键处理函数"""
        def handler():
            self._hotkey_bad(zh_name)
        return handler

    def _hotkey_good(self):
        if self._focus_is_text_input():
            return
        # 1 = 好图片：直接提交为好图片（与点击按钮等价）
        self.good_btn.setChecked(False)
        self.useless_btn.setChecked(False)
        self.uncertain_btn.setChecked(False)
        self._annotate_image('好图片')

    def _hotkey_uncertain(self):
        if self._focus_is_text_input():
            return
        self.uncertain_btn.setChecked(False)
        self.useless_btn.setChecked(False)
        self.good_btn.setChecked(False)
        self._annotate_image('不确定')

    def _hotkey_useless(self):
        """9 = 无用图像：直接提交（不具有评判价值，独立主分类）"""
        if self._focus_is_text_input():
            return
        self.useless_btn.setChecked(False)
        self.good_btn.setChecked(False)
        self.uncertain_btn.setChecked(False)
        self._annotate_image(AnnotationManager.USELESS_LABEL)

    def _hotkey_bad(self, zh_name):
        """3~8 = 切换某个坏图片问题（不直接提交，可多选后按 Enter）"""
        if self._focus_is_text_input():
            return
        for button in self.bad_buttons:
            if self.bad_button_map[button] == zh_name:
                button.setChecked(not button.isChecked())
                self._select_bad_category(button)
                break

    def _hotkey_last_bad(self):
        if self._focus_is_text_input():
            return
        self.apply_last_bad_categories()

    def _hotkey_submit(self):
        if self._focus_is_text_input():
            return
        self.submit_annotation()

    def _hotkey_prev(self):
        """← 上一张"""
        if self._focus_is_text_input():
            return
        self.prev_image()

    def _hotkey_next(self):
        """→ 下一张"""
        if self._focus_is_text_input():
            return
        self.next_image()

    def _hotkey_jump_unlabeled(self):
        """↑ 跳到第一张未标注"""
        if self._focus_is_text_input():
            return
        self.jump_to_first_unlabeled()

    def _hotkey_toggle_random(self):
        """↓ 切换随机浏览模式（走按钮勾选态，复用已有 toggled 逻辑）"""
        if self._focus_is_text_input():
            return
        self.random_mode_btn.setChecked(not self.random_mode_btn.isChecked())

    def submit_annotation(self):
        """提交标注"""
        bad_selected = any(btn.isChecked() for btn in self.bad_buttons)
        
        if not self.good_btn.isChecked() and not self.useless_btn.isChecked() \
                and not self.uncertain_btn.isChecked() and not bad_selected:
            QMessageBox.warning(self, '警告 / Warning', '⚠️ ' + self._tr('请选择图片分类（好图片、无用图像、不确定或坏图片的具体问题）'))
            return
        
        # 检查是否填写了必要信息
        if not self.metal_edit.text().strip():
            reply = QMessageBox.question(
                self, '提示 / Hint',
                self._tr('金属表面未填写，是否继续？\n\n建议填写完整信息以便后续分析。'),
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.No:
                return
        
        if bad_selected:
            self._annotate_image('坏图片')
        elif self.good_btn.isChecked():
            self._annotate_image('好图片')
        elif self.useless_btn.isChecked():
            self._annotate_image(AnnotationManager.USELESS_LABEL)
        else:
            self._annotate_image('不确定')
        
        # 重置按钮状态
        self.good_btn.setChecked(False)
        self.useless_btn.setChecked(False)
        self.uncertain_btn.setChecked(False)
        for btn in self.bad_buttons:
            btn.setChecked(False)
            btn.setText(self._tr(self.bad_button_map[btn]))
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #FFEBEE;
                    padding: 8px 12px;
                    border-radius: 4px;
                    font-size: 13px;
                }
                QPushButton:hover {
                    background-color: #FFCDD2;
                }
                QPushButton:checked {
                    background-color: #FF6B6B;
                    color: white;
                    font-weight: bold;
                }
            """)
    
    def update_stats(self):
        """更新统计信息"""
        stats = self.annotation_manager.get_statistics()
        total = stats["total"]
        good = stats["good"]
        bad = stats["bad"]
        useless = stats.get("useless", 0)

        # 计算不确定的数量
        uncertain = 0
        for ann in self.annotation_manager.annotations.values():
            if ann.get('label') == '不确定':
                uncertain += 1

        total_images = len(list(self.data_loader.iter_image_files())) if self.image_files else 0
        if total_images > 0:
            progress = f" ({total}/{total_images})"
        else:
            progress = ""

        self.stats_label.setText(f'📊 {self._tr("标注统计: 已标注 0 张")} {total} {self._tr("张")}  ✅{self._tr("好")}: {good}  ❌{self._tr("坏")}: {bad}  ❓{self._tr("不确定")}: {uncertain}  🚫{self._tr("无用")}: {useless}{progress}')

    def delete_all_annotations(self):
        """确认后删除所有标注数据"""
        reply = QMessageBox.question(
            self,
            self._tr('确认删除标注'),
            self._tr('确定要删除所有标注数据吗？此操作不可恢复。'),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        success, message = self.annotation_manager.delete_all_annotations()
        if success:
            self.instrument_edit.clear()
            self.molecule_edit.clear()
            for button in self.bad_buttons:
                button.setChecked(False)
                self._update_bad_button_style(button)
            self.prediction_label.setText(self._tr('预测结果: 无'))
            self.update_stats()
            self.statusBar().showMessage(self._tr(message))
            QMessageBox.information(self, '✅ ' + self._tr('成功'), self._tr(message))
        else:
            QMessageBox.critical(
                self,
                '错误 / Error',
                '❌ ' + self._tr('删除标注文件失败') + f': {message}'
            )
    
    def _fill_architecture_combo(self):
        """按当前语言填充架构下拉框，并恢复上次的选择。

        下拉项只显示「名称 · 参数量」，详细说明放在 tooltip 与下方说明行，
        避免 QComboBox 按最长文本撑宽整个右侧面板。
        """
        if not hasattr(self, 'arch_combo'):
            return

        language = getattr(self, 'language', 'zh')
        current = self.arch_combo.currentData()

        self.arch_combo.blockSignals(True)
        self.arch_combo.clear()
        for key, name, params, zh_note, en_note in Config.AVAILABLE_ARCHITECTURES:
            note = en_note if language == 'en' else zh_note
            self.arch_combo.addItem(f'{name} · {params}', key)
            self.arch_combo.setItemData(
                self.arch_combo.count() - 1, note, Qt.ToolTipRole
            )

        target = current
        if not target:
            target = QSettings('STMAnnotation', 'STMAnnotationSys').value(
                'model/architecture', Config.MODEL_ARCHITECTURE
            )
        index = self.arch_combo.findData(target)
        self.arch_combo.setCurrentIndex(index if index >= 0 else 0)
        self.arch_combo.blockSignals(False)
        self._update_architecture_hint()

    def _update_architecture_hint(self):
        """说明行：通用提示 + 当前架构的一句话描述（过长会自动换行）。"""
        if not hasattr(self, 'arch_hint_label'):
            return
        note = ''
        if hasattr(self, 'arch_combo') and self.arch_combo.currentIndex() >= 0:
            note = str(self.arch_combo.itemData(
                self.arch_combo.currentIndex(), Qt.ToolTipRole
            ) or '')
        hint = self._tr(ARCHITECTURE_HINT_TEXT)
        if getattr(self, 'binary_mode', False):
            data = str(self.arch_combo.currentData() or '')
            if data == 'binary:gbdt':
                hint = self._tr(
                    '二元模型：GBDT 直接建模 307 维特征（推荐，与网络架构无关）。'
                    '切换到 CNN 项可训练对照模型，两种后端的模型文件独立保存。'
                )
            elif data.startswith('binary:cnn:'):
                arch = data.split(':', 2)[2]
                hint = self._tr(
                    '二元对照模型：CNN（') + Config.architecture_display_name(arch) + self._tr(
                    '）。精度通常低于 GBDT，仅用于论文对比；'
                    '两种后端的模型文件独立保存、互不覆盖。'
                )
            self.arch_hint_label.setText(hint)
            return
        self.arch_hint_label.setText(
            f'{hint}\n{self._tr("当前：")}{note}' if note else hint)

    def _sync_binary_backend_ui(self):
        """按分类模式重填下拉框：多分类=网络架构，二元=模型后端。

        二元模式的 GBDT 后端与网络架构无关（同一个 GBDT，切架构结果
        逐位相同），如果只把架构列表原样摆着，用户会误以为训练管线坏了。
        因此二元模式下下拉框直接变成「模型后端」选择：GBDT（推荐）+
        各 CNN 架构（论文对照用）。两种后端的模型文件独立保存、互不覆盖。
        """
        if not hasattr(self, 'arch_combo'):
            return
        binary = getattr(self, 'binary_mode', False)
        if hasattr(self, 'arch_label'):
            self.arch_label.setText(self._tr('模型后端' if binary else '模型架构'))
        if binary:
            self._fill_binary_backend_combo()
        else:
            self._fill_architecture_combo()
        self._update_architecture_hint()

    def _fill_binary_backend_combo(self):
        """二元模式的下拉项：GBDT（推荐）+ 各 CNN 架构（对照实验）。"""
        settings = QSettings('STMAnnotation', 'STMAnnotationSys')
        current = self.arch_combo.currentData()
        self.arch_combo.blockSignals(True)
        self.arch_combo.clear()
        self.arch_combo.addItem(self._tr('GBDT（推荐）'), 'binary:gbdt')
        self.arch_combo.setItemData(
            self.arch_combo.count() - 1,
            self._tr('梯度提升树直接建模 307 维特征；实测 AUC 0.85+，'
                     'CNN 仅 0.60。与网络架构无关。'),
            Qt.ToolTipRole
        )
        for key, name, params, _zh, _en in Config.AVAILABLE_ARCHITECTURES:
            self.arch_combo.addItem(
                self._tr('CNN · ') + f'{name} · {params}', f'binary:cnn:{key}')
            self.arch_combo.setItemData(
                self.arch_combo.count() - 1,
                self._tr('CNN 对照后端：把特征铺成图像训练，速度慢且精度通常'
                         '低于 GBDT，用于论文对比实验。'),
                Qt.ToolTipRole
            )
        target = current or settings.value('model/binary_backend', 'binary:gbdt')
        index = self.arch_combo.findData(target)
        self.arch_combo.setCurrentIndex(index if index >= 0 else 0)
        self.arch_combo.blockSignals(False)

    def _release_train_thread(self):
        """训练线程结束后释放 Python 侧引用，供下一次训练重建。"""
        self._train_thread = None
        self._train_worker = None

    def _training_running(self) -> bool:
        """是否有训练线程在跑（对已被销毁的 QThread 包装对象也安全）。

        ⚠️ 踩过的坑：线程结束后调了 deleteLater()，C++ 对象被释放，但 Python
        侧 self._train_thread 还指向那个包装对象；第二次点训练时 isRunning()
        直接抛 "wrapped C/C++ object of type QThread has been deleted"，
        异常从槽函数冒出去 → 整个程序崩溃。
        """
        thread = getattr(self, '_train_thread', None)
        if thread is None:
            return False
        try:
            return bool(thread.isRunning())
        except RuntimeError:
            self._train_thread = None
            self._train_worker = None
            return False

    # ------------------------------------------------------------------
    # 分类模式（多分类 / 二元好-坏）
    # ------------------------------------------------------------------
    def on_binary_mode_toggled(self, checked: bool):
        """切换多分类 / 二元（好图 vs 坏图）模式。

        两种模式类别数不同、模型互不兼容，各自保存独立的模型文件；
        切换后自动尝试加载该模式已保存的模型，没有就提示先训练。
        """
        self.binary_mode = bool(checked)
        QSettings('STMAnnotation', 'STMAnnotationSys').setValue(
            'model/binary_mode', self.binary_mode
        )
        self._sync_binary_backend_ui()

        loaded = self.training_manager.load_model(binary=self.binary_mode)
        if hasattr(self, 'predict_btn'):
            self.predict_btn.setEnabled(loaded)

        mode_text = self._tr('二元分类（好/坏）') if checked else self._tr('多分类')
        if loaded:
            self.statusBar().showMessage(
                '✅ ' + f'{mode_text}: {self._tr("已加载对应模型")}'
                + self._loaded_model_note()
            )
        elif hasattr(self, 'predict_btn'):
            # initUI 阶段按钮尚未建齐时不弹状态栏，交给随后的 load_models
            self.statusBar().showMessage(
                '⚠️ ' + f'{mode_text}: {self._tr("未找到对应模型，请先训练")}'
            )
        print(f'[分类模式] {"二元（好/坏）" if checked else "多分类"}'
              f'，模型{"已加载" if loaded else "未找到"}')

    def train_model(self):
        """训练模型（后台线程：提特征 + 训练，进度条实时刷新，可取消）"""
        if self._training_running():
            QMessageBox.information(
                self, self._tr('提示'),
                self._tr('已有训练任务在进行中，请等它结束或取消后再开始。')
            )
            return

        combo_data = str(self.arch_combo.currentData() or '')
        binary_backend = None
        if self.binary_mode and combo_data.startswith('binary:'):
            parts = combo_data.split(':')
            binary_backend = parts[1]          # 'gbdt' / 'cnn'
            architecture = (parts[2] if len(parts) > 2
                            else Config.MODEL_ARCHITECTURE)
            QSettings('STMAnnotation', 'STMAnnotationSys').setValue(
                'model/binary_backend', combo_data
            )
        else:
            architecture = combo_data or Config.MODEL_ARCHITECTURE
            QSettings('STMAnnotation', 'STMAnnotationSys').setValue(
                'model/architecture', architecture
            )
        architecture_name = Config.architecture_display_name(architecture)

        self._train_cancelled = [False]
        self._train_thread = QThread()
        self._train_worker = TrainingWorker(
            self.annotation_manager, self.training_manager,
            architecture, self._train_cancelled,
            binary=self.binary_mode,
            binary_backend=binary_backend,
        )
        self._train_worker.moveToThread(self._train_thread)
        self._train_thread.started.connect(self._train_worker.run)

        # 进度对话框：用 QDialog + QProgressBar 而不是 QProgressDialog。
        # QProgressDialog.setValue() 内部会泵事件，槽函数执行中可能重入
        # finished 信号的处理（实测嵌套弹 QMessageBox 直接段错误）。
        progress = QDialog(self)
        progress.setObjectName('trainingProgressDialog')
        progress.setWindowTitle(self._tr('训练模型'))
        progress.setWindowModality(Qt.WindowModal)
        progress_layout = QVBoxLayout(progress)
        progress_label = QLabel(self._tr('正在提取训练特征…'))
        progress_label.setWordWrap(True)
        progress_bar = QProgressBar()
        progress_bar.setRange(0, 0)          # 0-0 = 忙碌滚动状态
        progress_cancel_btn = QPushButton(self._tr('取消'))
        progress_layout.addWidget(progress_label)
        progress_layout.addWidget(progress_bar)
        progress_layout.addWidget(progress_cancel_btn)
        progress.show()

        def _request_cancel():
            """点了取消：不立刻杀线程，等当前 epoch 结束（训练侧每 epoch 检查）。"""
            self._train_cancelled[0] = True
            progress_label.setText(
                self._tr('正在停止训练…（当前 epoch 结束后生效，最多再等一两分钟）')
            )
            progress_cancel_btn.setEnabled(False)
            self.statusBar().showMessage(self._tr('正在停止训练…'))

        def _on_status(stage):
            """阶段切换：从提特征进入逐 epoch 训练。"""
            if stage == 'train':
                progress_bar.setRange(0, Config.MODEL_EPOCHS)
                progress_bar.setValue(0)
                progress_label.setText(
                    f'{self._tr("训练模型中，请稍候...")}\n{architecture_name}'
                )

        def _on_feature_progress(done, total):
            """特征提取进度（几千张图要跑几分钟）。"""
            progress_bar.setRange(0, max(int(total), 1))
            progress_bar.setValue(int(done))
            progress_label.setText(
                f'{self._tr("提取训练特征中")} {done}/{total}'
            )

        def _on_epoch(epoch, total, train_acc, val_acc):
            """逐 epoch 进度。"""
            if progress_bar.maximum() != total:
                progress_bar.setRange(0, int(total))
            progress_bar.setValue(int(epoch))
            progress_label.setText(
                f'{architecture_name}\n'
                f'Epoch {epoch}/{total}   '
                f'{self._tr("训练")}: {train_acc:.1%}   '
                f'{self._tr("验证")}: {val_acc:.1%}'
            )

        def _on_finished(ok, message):
            """训练结束（完成 / 失败 / 中止）：关进度框、恢复按钮、弹结果。"""
            progress.close()
            self.train_btn.setEnabled(True)
            self.arch_combo.setEnabled(True)

            if ok:
                self.predict_btn.setEnabled(True)
                self.statusBar().showMessage('✅ ' + self._tr('模型训练完成'))
                # 训练成功自动打开 HTML 报告（路径由 TrainingManager 写入 stats；
                # 打不开浏览器不影响结果展示）
                report_path = self.training_manager.training_stats.get(
                    'report_path')
                if report_path and os.path.exists(report_path):
                    try:
                        QDesktopServices.openUrl(QUrl.fromLocalFile(report_path))
                    except Exception as open_error:  # noqa: BLE001
                        print(f'打开训练报告失败: {open_error}')
                QMessageBox.information(self, '✅ ' + self._tr('成功'), message)
            else:
                self.statusBar().showMessage('❌ ' + self._tr('训练失败'))
                QMessageBox.warning(self, '警告 / Warning', message)

        progress_cancel_btn.clicked.connect(_request_cancel)
        self._train_worker.status.connect(_on_status)
        self._train_worker.feature_progress.connect(_on_feature_progress)
        self._train_worker.epoch.connect(_on_epoch)
        self._train_worker.finished_ok.connect(_on_finished)
        self._train_worker.finished_ok.connect(self._train_thread.quit)
        self._train_worker.finished_ok.connect(self._train_worker.deleteLater)
        self._train_thread.finished.connect(self._train_thread.deleteLater)
        # 线程结束后清空引用：下一次训练必须重新建 QThread。
        # 用 singleShot 延后一拍，避免在 finished 信号派发过程中就把对象释放掉。
        self._train_thread.finished.connect(
            lambda: QTimer.singleShot(0, self._release_train_thread)
        )

        self.train_btn.setEnabled(False)
        self.arch_combo.setEnabled(False)
        self.statusBar().showMessage(
            f'{self._tr("训练模型中")}: {architecture_name}'
        )
        self._train_thread.start()
    
    def save_model(self):
        """保存模型"""
        self.training_manager.save_model()
        self.statusBar().showMessage('✅ ' + self._tr('模型已保存'))
    
    def load_model_from_file(self):
        """从文件加载模型"""
        filepath, _ = QFileDialog.getOpenFileName(
            self, self._tr("选择模型文件"), "", "模型文件 (*.pkl *.pth *.h5)"
        )
        if filepath:
            base_path = os.path.splitext(filepath)[0]
            if self.training_manager.load_model():
                QMessageBox.information(self, '✅ ' + self._tr('成功'), self._tr('模型加载成功'))
                self.predict_btn.setEnabled(True)
            else:
                QMessageBox.warning(self, '警告 / Warning', '❌ ' + self._tr('模型加载失败'))

    def delete_model(self):
        """确认后删除已保存的模型数据"""
        reply = QMessageBox.question(
            self,
            self._tr('确认删除模型'),
            self._tr('确定要删除已保存的模型数据吗？此操作不可恢复。'),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        success, message = self.training_manager.delete_model()
        if success:
            self.predict_btn.setEnabled(False)
            self.prediction_label.setText(self._tr('预测结果: 无'))
            self.statusBar().showMessage(self._tr(message))
            QMessageBox.information(self, '✅ ' + self._tr('成功'), self._tr(message))
        else:
            QMessageBox.critical(
                self,
                '错误 / Error',
                '❌ ' + self._tr('删除模型文件失败') + f': {message}'
            )
    
    def predict_current(self):
        """预测当前图像"""
        if not self.current_json_data:
            QMessageBox.warning(self, '警告 / Warning', '⚠️ ' + self._tr('请先加载图像数据'))
            return
        
        from utils.feature_extractor import FeatureExtractor
        extractor = FeatureExtractor()
        features = extractor.extract_features(
            self.current_json_data,
            self.data_loader.find_image_path(self.current_image_file)
            or os.path.join(self.data_loader.image_dir, self.current_image_file)
        )
        
        if features is None:
            QMessageBox.warning(self, '警告 / Warning', '⚠️ ' + self._tr('特征提取失败'))
            return
        
        probabilities = self.training_manager.predict_probabilities(features)
        if probabilities:
            good_probability = probabilities.get('好图片', 0.0)
            bad_probabilities = {
                name: probability
                for name, probability in probabilities.items()
                if name != '好图片'
            }
            bad_probability = sum(bad_probabilities.values())
            # 二元模式用验证集校准的判定阈值（而不是固定 50%）：
            # 好图只需 p(好图) 达到阈值即判好，避免模型偏向多数类（坏图）
            decision_threshold = None
            if self.binary_mode:
                decision_threshold = getattr(
                    self.training_manager.classifier, 'decision_threshold', None)
            is_good_prediction = good_probability >= bad_probability
            if decision_threshold is not None:
                is_good_prediction = good_probability >= float(decision_threshold)
            threshold_hint = (
                f' · {self._tr("判定阈值")} {float(decision_threshold):.2f}'
                if decision_threshold is not None else ''
            )
            if is_good_prediction:
                result_text = (
                    f'🎯 {self._tr("预测结果")}: 好图片 '
                    f'({self._tr("置信度")}: {good_probability:.1%})'
                    f'{threshold_hint}'
                )
            elif self.binary_mode:
                # 二元模式没有"原因"类别，只报好/坏及其概率
                result_text = (
                    f'🎯 {self._tr("预测结果")}: 坏图片 '
                    f'({self._tr("置信度")}: {bad_probability:.1%})'
                    f'{threshold_hint}'
                )
            else:
                reasons = '\n'.join(
                    f'  • {name}: {probability:.1%}'
                    for name, probability in sorted(
                        bad_probabilities.items(),
                        key=lambda item: item[1],
                        reverse=True
                    )
                )
                result_text = (
                    f'🎯 {self._tr("预测结果")}: 坏图片\n'
                    f'可能原因:\n{reasons}'
                )
            self.prediction_label.setText(result_text)
        else:
            QMessageBox.warning(self, '警告 / Warning', '⚠️ ' + self._tr('预测失败'))
    
    def open_auto_label_dialog(self):
        """自动标注：确认开始 → 模型预测 → 人工逐张复核。

        复核中可直接保存、勾选/取消问题标签修正后保存，或删除标注
        （视为未标注）。结束后从磁盘重新加载标注并刷新统计。
        """
        from views.widgets.auto_label_dialog import (AutoLabelDialog,
                                                     AutoLabelReviewDialog)
        dialog = AutoLabelDialog(self)
        if dialog.exec_() != QDialog.Accepted or not dialog.results:
            self.update_stats()
            return

        review = AutoLabelReviewDialog(dialog.results, self)
        review.exec_()

        # 复核窗口用独立 AnnotationManager 写盘，这里重新加载内存数据
        self.annotation_manager.load_all_annotations()
        self.update_stats()
    
    # ------------------------------------------------------------------
    # 按分类归档图片
    # ------------------------------------------------------------------
    ORGANIZE_MENU_TEXT = '优化操作'

    def organize_images(self):
        """把已确定分类的图片移动到对应的类别文件夹。

        - 好图片 -> images/good
        - 无用图像 -> images/useless（与 good 并列，不进训练集）
        - 坏图片 -> images/bad/<类别>（如 不稳定 -> images/bad/unstable）
        - 坏图片有多个问题 -> images/bad/<类别1>+<类别2>
            如 图像模糊+不稳定 -> images/bad/blurry_image+unstable
            标签顺序固定，同一组合只对应一个目录
        - 不确定 -> 留在原文件夹，等待后续进一步区分
        """
        annotations = self.annotation_manager.annotations
        if not annotations:
            QMessageBox.warning(self, '警告 / Warning', '⚠️ ' + self._tr('没有标注数据，请先标注图片'))
            return

        image_dir = self.data_loader.image_dir or self.image_dir_edit.text() or Config.IMAGE_DIR
        organizer = ImageOrganizer(image_dir)

        # 1) 先做一次试算，把结果交用户确认
        preview = organizer.organize(annotations, dry_run=True)
        if preview['moved'] == 0:
            QMessageBox.information(
                self, '提示 / Hint',
                'ℹ️ ' + self._tr('没有可归档的图片') + '\n\n' + (organizer.build_plan_text(preview) or '')
            )
            return

        confirmed = self._confirm_organize(organizer, preview)
        if not confirmed:
            return

        # 2) 真正移动
        try:
            result = organizer.organize(annotations, dry_run=False)
        except Exception as error:  # noqa: BLE001
            QMessageBox.critical(
                self, '错误 / Error',
                '❌ ' + self._tr('归档失败') + f': {error}'
            )
            return

        # 3) 从当前序列里摘掉已被移走的图片，避免停在空图上
        moved_names = {name for name, _ in result['moved_list']}
        if moved_names:
            self.image_files = [n for n in self.image_files if n not in moved_names]
            self.current_index = min(self.current_index, max(len(self.image_files) - 1, 0))
            if self.image_files:
                self.load_current_image()
            else:
                self.current_image_file = None
                self.current_json_data = None
                self.filename_label.setText(f'📄 {self._tr("当前文件: 无")}')
                self.image_label.setText('🎉 ' + self._tr('没有可归档的图片'))
                self.image_label.setAlignment(Qt.AlignCenter)
                self.image_label.original_pixmap = None

        self.update_stats()
        archived_total = sum(organizer.count_archived().values())

        # 生成 HTML 报告（每个组合目录一组缩略图，方便快速核对）
        report_path = ''
        try:
            report_path = organizer.build_html_report(result)
        except Exception as error:  # noqa: BLE001 - 报告失败不影响归档结果
            report_path = ''
            print(f'[archive] HTML 报告生成失败: {error}')

        summary_lines = [
            '✅ ' + self._tr('归档完成'),
            '',
            f"{self._tr('移动图片')}: {result['moved']} {self._tr('张')}",
            f"{self._tr('留在原处')}: {result['skipped']} {self._tr('张')}",
        ]
        if result['failed']:
            summary_lines.append(f"{self._tr('处理失败')}: {result['failed']} {self._tr('张')}")
        already = result.get('already', 0)
        if already:
            summary_lines.append(f"{self._tr('已在归档目录')}: {already} {self._tr('张')}")
        summary_lines.append('')
        summary_lines.append(organizer.build_plan_text(result))
        summary_lines.append('')
        summary_lines.append(f"{self._tr('已归档的图片')}: {archived_total} {self._tr('张')}")
        if report_path:
            summary_lines.append('')
            summary_lines.append('📄 ' + self._tr('详细报告已生成'))

        box = QMessageBox(self)
        box.setWindowTitle('✅ ' + self._tr('归档完成'))
        box.setIcon(QMessageBox.Information)
        box.setText('\n'.join(summary_lines))
        view_report_btn = None
        if report_path:
            box.setDetailedText(report_path)
            view_report_btn = box.addButton(self._tr('查看报告'), QMessageBox.ActionRole)
        restore_btn = box.addButton(self._tr('还原'), QMessageBox.ActionRole)
        box.addButton(QMessageBox.Ok)
        box.exec_()

        clicked = box.clickedButton()
        if view_report_btn is not None and clicked is view_report_btn and report_path:
            self._open_report(report_path)
            return
        if clicked is restore_btn:
            self.restore_archived_images(organizer)

    def _open_report(self, path: str):
        """用系统默认浏览器打开报告文件。"""
        try:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(path)))
        except Exception as error:  # noqa: BLE001
            QMessageBox.information(
                self, '提示 / Hint',
                self._tr('报告已保存到') + f':\n{path}\n\n({error})'
            )

    def _confirm_organize(self, organizer: ImageOrganizer, preview: Dict) -> bool:
        """归档前的确认对话框：显示将要移动的数量与目录分布。"""
        dialog = QDialog(self)
        dialog.setWindowTitle(self._tr('确认归档图片'))
        dialog.setModal(True)
        dialog.setMinimumWidth(560)

        layout = QVBoxLayout(dialog)
        layout.setSpacing(8)

        head = QLabel(
            f"{self._tr('请确认要执行的操作：')}\n"
            f"📦 {self._tr('移动图片')}: {preview['moved']} {self._tr('张')}    "
            f"⏸️ {self._tr('留在原处')}: {preview['skipped']} {self._tr('张')}"
        )
        head.setStyleSheet("font-size: 14px; font-weight: bold; padding: 4px;")
        layout.addWidget(head)

        detail = QTextEdit()
        detail.setReadOnly(True)
        detail.setStyleSheet("font-family: Consolas, 'Microsoft YaHei'; font-size: 12px;")
        detail.setText(organizer.build_plan_text(preview))
        layout.addWidget(detail)

        btn_row = QHBoxLayout()
        archive_btn = QPushButton('📂 ' + self._tr('归档图片'))
        archive_btn.setStyleSheet(
            "background-color: #00897B; color: white; padding: 9px; "
            "font-size: 13px; font-weight: bold; border-radius: 3px;"
        )
        cancel_btn = QPushButton(self._tr('取消'))
        cancel_btn.setStyleSheet("padding: 9px; font-size: 13px;")
        btn_row.addWidget(archive_btn)
        btn_row.addWidget(cancel_btn)
        layout.addLayout(btn_row)

        archive_btn.clicked.connect(dialog.accept)
        cancel_btn.clicked.connect(dialog.reject)

        return dialog.exec_() == QDialog.Accepted

    def restore_archived_images(self, organizer: Optional[ImageOrganizer] = None):
        """把 good/ 与 bad/<类别>/ 里的图片移回原文件夹。

        标注文件始终留在 annotations/ 里没被动过，所以还原后分类、仪器、
        分子、金属等信息都在，无需重新标注。
        """
        image_dir = self.data_loader.image_dir or self.image_dir_edit.text() or Config.IMAGE_DIR
        organizer = organizer or ImageOrganizer(image_dir)

        counts = organizer.count_archived()
        total = sum(counts.values())
        if total == 0:
            QMessageBox.information(self, '提示 / Hint', 'ℹ️ ' + self._tr('没有找到已归档的图片'))
            return

        detail_lines = ['📁 ' + self._tr('已归档的图片') + ':']
        for folder, count in sorted(counts.items()):
            try:
                shown = os.path.relpath(folder, image_dir)
            except ValueError:
                shown = folder
            detail_lines.append(f'   {shown}  →  {count} {self._tr("张")}')

        reply = QMessageBox.question(
            self,
            self._tr('确认还原归档图片'),
            self._tr('把已归档图片移回原文件夹') + '？\n\n'
            + '\n'.join(detail_lines)
            + '\n\n' + self._tr('之前归档的图片已移回原文件夹，并保留原分类'),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        try:
            result = organizer.restore_from_folders()
        except Exception as error:  # noqa: BLE001
            QMessageBox.critical(self, '错误 / Error', '❌ ' + self._tr('归档失败') + f': {error}')
            return

        # 还原后补写标注：优先保留标注文件里已有的分类（用户可能归档后
        # 又改过分类），只有确实没有标注文件时才用文件夹反推的分类。
        for image_name, (folder_label, folder_categories) in result['restored'].items():
            existing = self.annotation_manager.get_annotation(image_name)
            if existing and existing.get('label') not in (None, '', '未分类'):
                # 标注文件仍在且已有分类 → 完全不动它（save_annotation 现在会合并保留附加字段）
                continue
            self.annotation_manager.save_annotation(image_name, folder_label, folder_categories)

        # 重新扫描原目录（含归档子目录），让还原的图片回到浏览序列
        self.data_loader.image_dir = image_dir
        self.image_files = self.data_loader.load_image_file_list()
        self.current_index = 0
        if self.image_files:
            self.load_current_image()
        self.update_stats()

        message = [
            '✅ ' + self._tr('还原归档成功'),
            '',
            f"{self._tr('已还原')}: {len(result['restored'])} {self._tr('张')}",
        ]
        if result['failed']:
            message.append(f"{self._tr('处理失败')}: {len(result['failed'])} {self._tr('张')}")
            for name, reason in result['failed'][:10]:
                message.append(f'   {name}: {reason}')
        # 配套文件（json / csv）同步还原的计数，有才显示
        unit = self._tr('个')
        sidecar = []
        if result.get('json_restored'):
            sidecar.append('🗂️ json %d %s' % (len(result['json_restored']), unit))
        if result.get('csv_restored'):
            sidecar.append('📊 csv %d %s' % (len(result['csv_restored']), unit))
        if sidecar:
            message.append('')
            message.append(f"{self._tr('同步还原的配套文件')}: "
                           + '  |  '.join(s.strip() for s in sidecar))
        if result['restored']:
            message.append('')
            message.append(self._tr('之前归档的图片已移回原文件夹，并保留原分类'))

        QMessageBox.information(self, '✅ ' + self._tr('还原归档成功'), '\n'.join(message))

    def _build_annotation_report(self, annotations: Dict) -> Dict:
        """统计标注数据，生成报告数据与摘要文本。

        口径（与 AnnotationManager.label_kind 一致）：
        - 好图片: label == '好图片'
        - 不确定: label == '不确定'
        - 未分类: label 为空或 '未分类'
        - 坏图片: 其余全部（主标签是具体问题，如"图像模糊"；
          旧自动标注数据可能是"坏图片"）——此前只统计
          label == '坏图片'，导致坏图恒为 0、原因分布恒为空。
        """
        total = len(annotations)
        good_count = uncertain_count = uncategorized_count = bad_count = 0
        bad_reasons = {}
        metal_stats = {}
        instrument_stats = {}
        molecule_stats = {}

        for ann in annotations.values():
            kind = AnnotationManager.label_kind(ann)

            metal = ann.get('metal') or '未知'
            metal_stats[metal] = metal_stats.get(metal, 0) + 1
            instrument = ann.get('instrument') or '未知'
            instrument_stats[instrument] = instrument_stats.get(instrument, 0) + 1
            molecule = ann.get('molecule') or '未知'
            molecule_stats[molecule] = molecule_stats.get(molecule, 0) + 1

            if kind == 'good':
                good_count += 1
                continue
            if kind == 'uncertain':
                uncertain_count += 1
                continue
            if kind == 'uncategorized':
                uncategorized_count += 1
                continue

            bad_count += 1
            reasons = AnnotationManager.bad_reasons_of(ann) or ['未注明原因']
            for cat in reasons:
                bad_reasons[cat] = bad_reasons.get(cat, 0) + 1

        def _pct(count: int, base: int) -> str:
            return f'{count / base * 100:.1f}%' if base > 0 else '0%'

        report_data = {
            'report_generated': datetime.now().isoformat(),
            'summary': {
                'total_images': total,
                'good_images': good_count,
                'bad_images': bad_count,
                'uncertain_images': uncertain_count,
                'uncategorized_images': uncategorized_count,
                'good_percentage': _pct(good_count, total),
                'bad_percentage': _pct(bad_count, total),
                'uncertain_percentage': _pct(uncertain_count, total),
                'uncategorized_percentage': _pct(uncategorized_count, total),
            },
            'bad_reasons': bad_reasons,
            'bad_reason_percentages': {
                reason: _pct(count, bad_count)
                for reason, count in bad_reasons.items()
            },
            'metal_statistics': metal_stats,
            'instrument_statistics': instrument_stats,
            'molecule_statistics': molecule_stats,
            'annotations': {}
        }

        for image_file, ann in annotations.items():
            report_data['annotations'][image_file] = {
                'label': ann.get('label', '未知'),
                'bad_categories': ann.get('bad_categories', []),
                'instrument': ann.get('instrument', ''),
                'molecule': ann.get('molecule', ''),
                'metal': ann.get('metal', ''),
                'timestamp': ann.get('timestamp', '未知'),
                'annotator': ann.get('annotator', '未知')
            }

        # ---- 摘要文本 ----
        summary_text = f"""
📊 {self._tr("标注报告已生成")}!

📁 {self._tr("保存位置")}: {{report_file}}

📈 {self._tr("统计摘要")}
{'━' * 40}
{self._tr("已标注图片")}: {total}
✅ {self._tr("好图片")}: {good_count} ({report_data['summary']['good_percentage']})
❌ {self._tr("坏图片")}: {bad_count} ({report_data['summary']['bad_percentage']})
❓ {self._tr("不确定")}: {uncertain_count} ({report_data['summary']['uncertain_percentage']})
"""
        if uncategorized_count:
            summary_text += (f'⬜ {self._tr("未分类")}: {uncategorized_count} '
                             f'({report_data["summary"]["uncategorized_percentage"]})\n')

        summary_text += f"""
📋 {self._tr("坏图片原因分布")}
{'━' * 40}
"""
        if bad_reasons:
            for reason, count in sorted(bad_reasons.items(),
                                        key=lambda x: x[1], reverse=True):
                percentage = count / bad_count * 100 if bad_count > 0 else 0
                filled = int(percentage / 5)
                bar = '█' * filled + '░' * (20 - filled)
                summary_text += (f'{reason}: {count} {self._tr("张")}'
                                 f'  {bar} {percentage:.1f}%\n')
            if bad_count > 0:
                summary_text += (f'\n（{self._tr("占坏图比例，多问题图片会在多个原因中各计一次")}）\n')
        else:
            summary_text += '🎉 ' + self._tr('没有坏图片') + '！\n'

        if metal_stats:
            summary_text += f"\n📋 {self._tr('金属表面分布')}\n{'━' * 40}\n"
            for metal, count in sorted(metal_stats.items(), key=lambda x: x[1], reverse=True):
                percentage = count / total * 100
                filled = int(percentage / 5)
                bar = '█' * filled + '░' * (20 - filled)
                summary_text += f'{metal}: {count} {self._tr("张")}  {bar} {percentage:.1f}%\n'

        return {'report_data': report_data, 'summary_text': summary_text}

    def generate_report(self):
        """生成标注报告"""
        try:
            annotations = self.annotation_manager.annotations

            if not annotations:
                QMessageBox.warning(self, '警告 / Warning', '⚠️ ' + self._tr('没有标注数据，请先标注图片'))
                return

            built = self._build_annotation_report(annotations)
            report_data = built['report_data']
            summary_text = built['summary_text']

            os.makedirs(Config.REPORT_DIR, exist_ok=True)

            report_file = os.path.join(
                Config.REPORT_DIR,
                f'annotation_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
            )
            with open(report_file, 'w', encoding='utf-8') as f:
                json.dump(report_data, f, indent=2, ensure_ascii=False)

            summary_text = summary_text.replace('{report_file}', report_file)

            QMessageBox.information(self, '📊 ' + self._tr('报告已生成'), summary_text)

        except Exception as e:
            QMessageBox.critical(self, '错误 / Error', f'❌ {self._tr("生成报告失败")}: {str(e)}')
    
    def closeEvent(self, event):
        """关闭事件 - 保存状态"""
        # 训练在后台线程跑：退出前先置取消位，等当前 epoch 结束，
        # 否则应用退出时线程还活着会直接崩溃（QThread destroyed while running）
        if self._training_running():
            thread = self._train_thread
            self._train_cancelled[0] = True
            reply = QMessageBox.question(
                self, self._tr('确认退出'),
                self._tr('训练仍在后台进行，退出将中止训练'
                         '（当前 epoch 结束后停止）。\n确定要退出吗？'),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            if reply != QMessageBox.Yes:
                event.ignore()
                return
            self.statusBar().showMessage(self._tr('正在停止训练…'))
            thread.wait()

        reply = QMessageBox.question(
            self, self._tr('确认退出'),
            self._tr('确定要退出程序吗？\n所有标注已自动保存。'),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            event.accept()
        else:
            event.ignore()