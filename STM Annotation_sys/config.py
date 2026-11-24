# config.py - 修改比例尺参数
import glob
import os
import re
import sys

class Config:
    """应用程序配置 - 针对1万+数据集优化"""
    
    # 基础路径
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    IMAGE_DIR = os.path.join(DATA_DIR, 'images')
    GOOD_IMAGE_DIR = os.path.join(IMAGE_DIR, 'good')
    BAD_IMAGE_DIR = os.path.join(IMAGE_DIR, 'bad')
    JSON_DIR = os.path.join(DATA_DIR, 'json')
    #: SXM 导出的逐张 CSV 数据（<stem>.csv），与图片同 stem，可选目录
    CSV_DIR = os.path.join(DATA_DIR, 'csv')
    ANNOTATION_DIR = os.path.join(DATA_DIR, 'annotations')
    REPORT_DIR = os.path.join(DATA_DIR, 'reports')
    #: 训练报告外部归档根目录：每次训练成功后，把 HTML + JSON + 论文图
    #: （PNG/SVG/PDF）同步归档到 <EXTERNAL_REPORTS_DIR>/paper_figures_<模型>/
    #: run_<时间戳>/，模型与文件夹一一对应；目录不存在时自动创建。
    EXTERNAL_REPORTS_DIR = os.path.join(os.path.dirname(BASE_DIR), 'reports')
    #: 每个模型文件夹保留的最近运行次数：第 3 次训练时自动删除第 1 次的
    #: run 文件夹，始终保留最近 2 次。只删 run_ 前缀的文件夹，手动放进
    #: 模型文件夹的其他文件不受影响。0 = 不限量。
    REPORT_KEEP_RUNS = 2
    #: 论文图导出用的解释器：需要 matplotlib（GUI 用的 py311 环境没有），
    #: 归档时用该解释器子进程跑 scripts/export_training_report_figures.py。
    #: 解释器不存在时自动跳过图片导出，HTML/JSON 仍会归档。
    FIGURE_EXPORT_PYTHON = sys.executable
    #: 训练特征缓存（按图片/JSON 的 mtime 失效，避免每次训练重算全部特征）
    CACHE_DIR = os.path.join(DATA_DIR, 'cache')
    #: Notion 实验记录导出目录（与程序目录同级：benchmark/notion csv）。
    #: 文件夹不存在时相关功能自动隐藏，不影响主流程。
    NOTION_CSV_BASENAME = 'notion csv'
    MODEL_DIR = os.path.join(BASE_DIR, 'models', 'saved_models')
    LOG_DIR = os.path.join(BASE_DIR, 'logs')
    SCRIPT_DIR = os.path.join(BASE_DIR, 'scripts')
    
    # ------------------------------------------------------------------
    # 比例尺配置文件 / SXM 元数据索引（按年份分片）
    # ------------------------------------------------------------------
    # 同一个索引文件是按年份分片存放的：
    #   scale_info_2021.json、scale_info_2022.json、...
    #   sxm_z_metadata_2021.json、sxm_z_metadata_2022.json、...
    # 原因是上游 SXM-png.py / SXM-csv.py 每次导出都会整表覆盖写，
    # 若两年数据写进同一个名字，后一年会直接盖掉前一年。
    # 读取侧（ScaleBarDrawer / check_scale_info）会自动扫描**全部**分片
    # 并合并成一张表，所以新增年份无需改任何代码。
    SCALE_INFO_BASENAME = 'scale_info'
    SXM_METADATA_BASENAME = 'sxm_z_metadata'
    INDEX_EXTENSION = '.json'
    #: 年份后缀形如 _2021（4 位数字）
    YEAR_SUFFIX_PATTERN = re.compile(r'^(?P<year>(19|20)\d{2})$')

    #: 旧命名（不带年份后缀）——仅作向后兼容，读取侧仍会认它。
    SCALE_INFO_FILE = os.path.join(DATA_DIR, 'scale_info.json')

    # 文件扩展名
    IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.sxm'}
    JSON_EXTENSIONS = {'.json'}
    CSV_EXTENSIONS = {'.csv'}
    ANNOTATION_EXTENSION = '.json'
    
    # 坏图片分类选项 - 精简版
    BAD_IMAGE_CATEGORIES = [
        ('仪器故障', 'instrument_failure'),
        ('噪音过大', 'excessive_noise'),
        ('针尖问题', 'tip_problem'),
        ('漂移', 'drift'),
        ('图像模糊', 'blurry_image'),
        ('不稳定', 'unstable')
    ]
    
    # 模型参数 - 针对大规模数据优化
    MODEL_EPOCHS = 50
    MIN_TRAINING_SAMPLES = 50
    BATCH_SIZE = 32
    TEST_SIZE = 0.2
    VALIDATION_SPLIT = 0.2
    EARLY_STOPPING_PATIENCE = 15
    
    # 模型类型: 'deep', 'wide', 'ensemble', 'hybrid'
    MODEL_TYPE = 'deep'
    
    # 主干网络架构（普通CNN已升级为 ResNet-50）
    MODEL_ARCHITECTURE = 'resnet50'
    # ResNet-50 输入尺寸（特征图会被放大到该尺寸）
    RESNET_INPUT_SIZE = 128
    # 是否冻结 ResNet-50 主干，仅训练分类头
    RESNET_FREEZE_BACKBONE = False
    RESNET_LEARNING_RATE = 1e-3
    RESNET_WEIGHT_DECAY = 1e-4
    # 类别加权交叉熵：按 inverse-frequency 加权，缓解"图像模糊/噪音过大占 82%"
    # 的类别不平衡（macro-F1 低、小类召回为 0 的主因之一）。
    # 脚本 train_resnet50.py 的 --class-weights 仍可显式覆盖。
    CLASS_WEIGHTED_LOSS = True
    #: 二元分类模式下「好图误判为坏图」的额外惩罚倍数（叠加在 inverse-frequency
    #: 权重之上）。模型曾学出"全部判坏图"的偷懒策略（好图 recall 0%），
    #: 该倍数把好图类损失放大，逼迫模型认真区分好图。越大越保守（宁可把
    #: 坏图判成好图也不轻易把好图判坏），按论文口径可自行调。
    #: ⚠️ 单靠放大权重会把最优解推到"全判好图"，因此同时用
    #: CLASS_WEIGHT_CAP 截断 + 平衡准确率选模型 + 验证集阈值校准。
    #: 代价档位实测（真实数据 GBDT）：×4 好图召回 51%/坏图 92%；
    #: ×8 60%/88%；×12 80%/72%（平衡准确率最高）；×16 88%/63%。
    BINARY_GOOD_IMAGE_PENALTY = 12.0
    #: 二元标定时「坏图误判为好图」的代价权重（相对 1 个错误样本）。
    #: 1.0 = 只看漏检好图（旧行为）；调高会把判定阈值往上推，
    #: 坏图召回上升、好图召回下降。与下面的召回下限配合使用。
    BINARY_BAD_AS_GOOD_PENALTY = 5.0
    #: 好图召回下限（0~1，0 表示关闭）。标定时只接受好图召回不低于该值的
    #: 阈值，避免为了压低「坏图判好」把好图也大量漏掉。
    #: 真实数据（5690：好 429 / 坏 5261，AUC 0.854）实测：
    #:   floor  阈值   准确率   平衡准确率  好图召回  坏图→好图
    #:   0.78   0.260  72.23%   75.37%     79.1%    298
    #:   0.76   0.285  74.25%   75.40%     76.7%    273
    #:   0.75   0.305  76.01%   75.81%     75.6%    252
    #:   0.74   0.315  76.80%   75.71%     74.4%    242   ← 默认
    #:   0.72   0.335  78.12%   75.35%     72.1%    225
    #:   0.70   0.335  78.12%   75.35%     72.1%    225
    BINARY_MIN_GOOD_RECALL = 0.74
    #: 类别权重上限（截断极端倍数，避免梯度被少数类彻底主导、训练震荡）。
    CLASS_WEIGHT_CAP = 20.0
    #: 训练塌缩守卫：训练结束后若验证集预测全部落在同一个类（平衡准确率
    #: 塌到 0.5，例如 Swin 用过大学习率时实测全判"好图片"、accuracy 仅 11%），
    #: 自动把学习率 ×COLLAPSE_RETRY_LR_FACTOR 重训一次，保留平衡准确率更高者。
    #: 重训不成功或仍退化时保留首次模型并给出提示。0/False = 关闭。
    COLLAPSE_RETRY_ENABLED = True
    COLLAPSE_RETRY_LR_FACTOR = 0.2
    #: 二元模式训练集的多数类（坏图）欠采样比例上限：坏图最多保留
    #: 「好图数量 × 该比例」。好图仅 7.5% 时 12:1 的失衡让模型学不到好图
    #: 特征；降到 3:1 左右能显著提升好图召回。0 = 关闭。
    #: 只对训练集生效——验证集始终保持原始分布，评估结果不失真。
    BINARY_TRAIN_BAD_RATIO = 3.0
    #: 二元模式的分类器后端：
    #:   'gbdt'（推荐）—— 手工特征是表格数据，梯度提升树实测 AUC 0.835、
    #:                   好图召回 ~70%；CNN 把特征铺成假图像，AUC 仅 0.60；
    #:   'cnn'         —— 沿用 CNN 管线（论文做对照实验时用）。
    BINARY_MODEL_BACKEND = 'gbdt'
    #: 二元 GBDT 使用的特征维度上限（0 = 全部 307 维）。
    #: 前 51 维 = 7 个扫描参数 + 44 个手工图像特征；后 256 维是分子轮廓
    #: 形状直方图，在二元任务上更像噪声：真实数据 10 次随机划分
    #: AUC 0.851 → 0.864（10/10 次更优），同好图召回下坏图召回 +2~3pp。
    BINARY_FEATURE_LIMIT = 51
    #: 二元 GBDT 的 bagging 成员数（多种子概率平均）。3 个成员在 5 次
    #: 随机划分上 AUC +0.008（5/5 更优），训练时间约 ×3（GBDT 本身秒级）。
    BINARY_GBDT_BAG = 3

    # ------------------------------------------------------------------
    # 可选的主干网络（界面下拉框的数据源，顺序即显示顺序）
    # (key, 显示名, 参数量, 中文说明, 英文说明)
    # 前三个是后加的现代架构，实现在 models/architectures.py
    # ------------------------------------------------------------------
    AVAILABLE_ARCHITECTURES = [
        ('resnet50', 'ResNet-50', '23.5M',
         '残差网络基线 · 50 层 Bottleneck',
         'Residual CNN baseline · 50-layer Bottleneck'),
        ('efficientnet_b0', 'EfficientNet-B0', '4.0M',
         '复合缩放轻量 CNN · MBConv + SE 注意力',
         'Compound-scaled light CNN · MBConv + SE'),
        ('resnet18', 'ResNet-18', '11.2M',
         '轻量残差网络 · 18 层 BasicBlock（替代 ConvNeXt-Tiny）',
         'Light residual CNN · 18-layer BasicBlock (replaces ConvNeXt-Tiny)'),
        ('swin_t', 'Swin-Tiny', '27.5M',
         '层级式 Transformer · 移位窗口自注意力',
         'Hierarchical Transformer · shifted-window attention'),
    ]

    # 各架构的训练超参预设：参数量大的模型用更小的学习率和更强的权重衰减，
    # 否则在几千张样本上很容易发散/过拟合。界面训练时自动套用。
    ARCHITECTURE_PRESETS = {
        'resnet50':        {'optimizer': 'adam',  'lr': 1e-3, 'weight_decay': 1e-4},
        'resnet18':        {'optimizer': 'adam',  'lr': 1e-3, 'weight_decay': 1e-4},
        'efficientnet_b0': {'optimizer': 'adam',  'lr': 8e-4, 'weight_decay': 1e-4},
        'convnext_tiny':   {'optimizer': 'adamw', 'lr': 5e-4, 'weight_decay': 1e-2},
        # swin_t 原用 adamw 5e-4 / wd 1e-2：真实二元数据实测训练塌缩
        # （验证集全判"好图片"，accuracy 仅 11%≈好图占比）；换 adam 1e-3 仍差
        # （36%）。adamw 1e-4 / wd 5e-3 正常：val_acc 76.5%，平衡准确率 74.5%。
        'swin_t':          {'optimizer': 'adamw', 'lr': 1e-4, 'weight_decay': 5e-3},
        'standard':        {'optimizer': 'adam',  'lr': 1e-3, 'weight_decay': 1e-4},
        'light':           {'optimizer': 'adam',  'lr': 1e-3, 'weight_decay': 1e-4},
    }

    @classmethod
    def available_architecture_keys(cls):
        """所有可选架构的 key（供脚本校验/界面遍历）。"""
        return [item[0] for item in cls.AVAILABLE_ARCHITECTURES]

    @classmethod
    def architecture_entry(cls, key):
        """按 key 取 (key, 显示名, 参数量, 中文说明, 英文说明)，未知 key 返回 None。"""
        for item in cls.AVAILABLE_ARCHITECTURES:
            if item[0] == key:
                return item
        return None

    @classmethod
    def architecture_display_name(cls, key):
        """架构的展示名；未知时原样返回 key。"""
        entry = cls.architecture_entry(key)
        return entry[1] if entry else str(key)

    @classmethod
    def architecture_preset(cls, key):
        """取该架构的训练超参预设（未知架构回退到 ResNet-50 的一套）。"""
        return dict(cls.ARCHITECTURE_PRESETS.get(key, cls.ARCHITECTURE_PRESETS['resnet50']))

    @classmethod
    def notion_csv_dir(cls):
        """Notion 实验记录目录（与程序目录同级）；不存在返回 None。"""
        path = os.path.join(os.path.dirname(cls.BASE_DIR), cls.NOTION_CSV_BASENAME)
        return path if os.path.isdir(path) else None
    
    # 模型文件
    MODEL_NAME = 'stm_classifier'
    MODEL_PATH = os.path.join(MODEL_DIR, MODEL_NAME)
    #: 二元分类（好图/坏图）模式的独立模型名：两种模式的类别数不同，
    #: 模型互不兼容，分开存放避免互相覆盖
    BINARY_MODEL_NAME = 'stm_classifier_binary'

    @classmethod
    def model_path_for_mode(cls, binary: bool) -> str:
        """按分类模式取模型文件路径前缀（不含扩展名）。"""
        name = cls.BINARY_MODEL_NAME if binary else cls.MODEL_NAME
        return os.path.join(cls.MODEL_DIR, name)

    @classmethod
    def model_path_for_arch(cls, architecture: str) -> str:
        """多分类按架构分文件的模型路径前缀（不含扩展名）。

        每个架构独立存档（stm_classifier_resnet50.pth …）：切换架构时
        加载「最新的那个」，训好的不同架构可以共存、来回对比，
        而不是永远共用同一个 stm_classifier.pth 互相覆盖。
        """
        return os.path.join(cls.MODEL_DIR, f'{cls.MODEL_NAME}_{architecture}')
    
    # 窗口初始尺寸（偏好的最大值；实际启动时会按屏幕可用区域收缩并居中，
    # 避免窗口比屏幕还宽导致右侧面板显示不全）
    WINDOW_WIDTH = 1600
    WINDOW_HEIGHT = 900
    
    # 图像显示尺寸
    IMAGE_DISPLAY_WIDTH = 600
    IMAGE_DISPLAY_HEIGHT = 500
    
    # 比例尺参数 - 最显眼大红色、无背景、底部、数字在上方
    SCALE_BAR_RATIO = 0.5          # 比例尺占图片宽度的比例（50% = 半张照片）
    SCALE_BAR_HEIGHT = 2           # 比例尺高度（像素）
    SCALE_BAR_PADDING = 15         # 比例尺距离边缘的间距（像素）
    SCALE_BAR_COLOR = '#FF0000'    # 最显眼的大红色
    
    # 批量处理参数
    BATCH_PROCESS_SIZE = 100
    MAX_WORKERS = 4
    
    # 特征提取参数
    USE_PCA = True
    PCA_COMPONENTS = 0.95
    
    # 日志
    LOG_LEVEL = 'INFO'
    LOG_FILE = os.path.join(LOG_DIR, 'app.log')
    
    # 随机选择参数
    RANDOM_SEED = 42
    DEFAULT_MANUAL_COUNT = 500
    DEFAULT_CONFIDENCE_THRESHOLD = 0.65

    # "不确定"类先验惩罚：预测时把"不确定"的概率乘以该系数后重新归一化，
    # 用于缩小"不确定"的判定范围——边界样本会落到真正的第二名类别
    # （如比较模糊的图会改判为"图像模糊"）。1.0 = 不惩罚。
    UNCERTAIN_PROBABILITY_FACTOR = 0.7

    # ---------- 小比例图模糊判定放宽策略 ----------
    # 规定：显示比例尺 < SMALL_SCALE_THRESHOLD_NM（10nm）的图一律视为
    # "小比例图"，其模糊判定按残差方程的放宽倍数 relief 进一步放松
    # （relief 由 utils/feature_extractor.py 的两段式残差方程给出，
    # 10nm 处 =1.0，5nm ≈1.58，3.5nm 及以下饱和于 ≈2.22）。
    #
    # 放宽方式：小比例图上"图像模糊"要足够自信才被保留，
    #   门槛 = min(MIN_CONFIDENCE + CONFIDENCE_GAIN*(relief-1), MAX_CONFIDENCE)
    # 未达门槛时把模糊概率压到第二名之下，判定落到第二名类别
    # （好图片/噪音过大/…）。大比例图（>=10nm）完全不受影响。
    SMALL_SCALE_THRESHOLD_NM = 10.0
    SMALL_SCALE_BLUR_RELIEF_ENABLED = True
    # 基准门槛：relief=1（10nm 边界）处的门槛值
    SMALL_SCALE_BLUR_MIN_CONFIDENCE = 0.60
    # 门槛随 relief 上升的斜率：5nm(relief 1.58) → 门槛 0.60+0.15*0.58 ≈ 0.687；
    # ≤3.5nm（relief 2.22）→ 0.783。取值来自 405 张标注图的门槛扫描：
    # 该点把"非模糊被误判为图像模糊"从 9.7%（旧）压到 6.5%，是实测折中点。
    SMALL_SCALE_BLUR_CONFIDENCE_GAIN = 0.15
    # 门槛上限，避免小比例图完全无法被判为模糊
    SMALL_SCALE_BLUR_MAX_CONFIDENCE = 0.90
    # 未达门槛时，"图像模糊"被压到"第二名 * 该系数"之下
    SMALL_SCALE_BLUR_LOSER_MARGIN = 0.95

    @classmethod
    def create_directories(cls):
        """创建所有需要的目录"""
        dirs = [
            cls.DATA_DIR,
            cls.IMAGE_DIR,
            cls.GOOD_IMAGE_DIR,
            cls.BAD_IMAGE_DIR,
            cls.JSON_DIR,
            cls.CSV_DIR,
            cls.ANNOTATION_DIR,
            cls.REPORT_DIR,
            cls.CACHE_DIR,
            cls.MODEL_DIR,
            cls.LOG_DIR,
            cls.SCRIPT_DIR
        ]
        for dir_path in dirs:
            os.makedirs(dir_path, exist_ok=True)
    
    @classmethod
    def get_image_files(cls):
        """获取所有图像文件"""
        if not os.path.exists(cls.IMAGE_DIR):
            return []
        return [f for f in os.listdir(cls.IMAGE_DIR) 
                if any(f.lower().endswith(ext) for ext in cls.IMAGE_EXTENSIONS)]
    
    @classmethod
    def get_json_files(cls):
        """获取所有JSON文件"""
        if not os.path.exists(cls.JSON_DIR):
            return []
        return [f for f in os.listdir(cls.JSON_DIR) 
                if any(f.lower().endswith(ext) for ext in cls.JSON_EXTENSIONS)]

    # ------------------------------------------------------------------
    # 年份分片索引：路径构造 / 扫描（读取侧与生成侧共用同一套规则）
    # ------------------------------------------------------------------
    @classmethod
    def year_suffix(cls, year) -> str:
        """返回年份后缀，如 2021 -> '_2021'。

        传 None / 空值时返回空串，表示"不带后缀"（旧命名）。
        """
        if year in (None, ''):
            return ''
        text = str(year).strip()
        return '_%s' % text

    @classmethod
    def scale_info_path(cls, year=None) -> str:
        """某一年份的 scale_info 文件路径。

        year=None 时返回不带后缀的旧命名路径（兼容旧数据）。
        """
        return os.path.join(
            cls.DATA_DIR,
            '%s%s%s' % (cls.SCALE_INFO_BASENAME, cls.year_suffix(year),
                        cls.INDEX_EXTENSION))

    @classmethod
    def sxm_metadata_path(cls, year=None) -> str:
        """某一年份的 sxm_z_metadata 文件路径。

        year=None 时返回不带后缀的旧命名路径（兼容旧数据）。
        """
        return os.path.join(
            cls.CSV_DIR,
            '%s%s%s' % (cls.SXM_METADATA_BASENAME, cls.year_suffix(year),
                        cls.INDEX_EXTENSION))

    @staticmethod
    def parse_year_suffix(filename: str):
        """从索引文件名里解析年份，解析不到返回 None。

        'scale_info_2021.json'    -> '2021'
        'sxm_z_metadata_2022.json' -> '2022'
        'scale_info.json'          -> None   （旧命名，无年份信息）
        """
        if not filename:
            return None
        stem = os.path.splitext(os.path.basename(filename))[0]
        if '_' not in stem:
            return None
        tail = stem.rsplit('_', 1)[-1]
        match = Config.YEAR_SUFFIX_PATTERN.match(tail)
        return match.group('year') if match else None

    @classmethod
    def iter_scale_info_files(cls):
        """列出 data/ 下全部 scale_info 分片（按年份升序，旧命名排最后）。

        匹配 scale_info.json 与 scale_info_<年>.json；
        排除迁移脚本留下的备份（如 scale_info_2021.json.bak）。
        """
        return cls._iter_index_files(cls.DATA_DIR, cls.SCALE_INFO_BASENAME)

    @classmethod
    def iter_sxm_metadata_files(cls):
        """列出 data/csv/ 下全部 sxm_z_metadata 分片（按年份升序）。"""
        return cls._iter_index_files(cls.CSV_DIR, cls.SXM_METADATA_BASENAME)

    @classmethod
    def _iter_index_files(cls, directory: str, basename: str):
        """通用分片扫描：<basename>.json 与 <basename>_<年>.json。

        返回 [路径]，按**加载优先级从低到高**排序：
        无年份的旧命名在最前（最容易被后续分片覆盖），
        带年份的分片按年份升序排在其后。

        这么排是因为合并用的是 ``dict.update``——后加载的覆盖先加载的，
        所以「排在后面」=「优先级更高」。旧命名代表早期未分片的数据，
        不应盖掉明确标注了年份的分片。
        """
        if not directory or not os.path.isdir(directory):
            return []
        prefix = basename + '_'
        found = []
        for entry in os.listdir(directory):
            if not entry.lower().endswith(cls.INDEX_EXTENSION):
                continue
            stem = os.path.splitext(entry)[0]
            if stem == basename:
                found.append((None, os.path.join(directory, entry)))
                continue
            if stem.startswith(prefix):
                year = cls.parse_year_suffix(entry)
                if year is not None:
                    found.append((year, os.path.join(directory, entry)))
        # None（旧命名）排最前 = 优先级最低；其余按年份升序
        found.sort(key=lambda item: (item[0] is not None, item[0] or ''))
        return [path for _year, path in found]
