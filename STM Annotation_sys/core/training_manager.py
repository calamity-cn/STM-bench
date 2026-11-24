# core/training_manager.py
import numpy as np
from collections import Counter
from typing import Dict, List, Tuple, Optional
from models.hybrid_classifier import HybridClassifier
from models.stm_classifier import STMClassifierCNN
from models.binary_classifier import BinaryFeatureClassifier
from config import Config
import glob
import os

class TrainingManager:
    """训练管理器"""
    
    def __init__(self):
        self.classifier = None
        self.is_trained = False
        self.training_stats = {}
        self.architecture = Config.MODEL_ARCHITECTURE
    
    def select_classifier(self, n_samples: int, architecture: Optional[str] = None,
                          binary: bool = False,
                          binary_backend: Optional[str] = None):
        """根据样本数量与所选架构创建分类器。

        architecture 为 None 时沿用 Config.MODEL_ARCHITECTURE（默认 ResNet-50）。
        新加的 EfficientNet-B0 / ConvNeXt-Tiny / Swin-Tiny 各自带学习率与权重
        衰减预设（见 Config.ARCHITECTURE_PRESETS），参数量大的模型用得更保守。

        binary=True 时走特征向量模型（GBDT，推荐）或所选架构的 CNN
        （论文对照）。307 维手工特征是表格数据，GBDT 实测 AUC 0.85+
        （CNN 把特征铺成假图像只有 0.60），因此 GBDT 是默认项。
        """
        architecture = architecture or Config.MODEL_ARCHITECTURE

        if binary:
            backend = binary_backend or getattr(
                Config, 'BINARY_MODEL_BACKEND', 'gbdt')
            if backend == 'gbdt':
                return BinaryFeatureClassifier()
            # 'cnn'：落到下方 CNN 分支，architecture 由界面传入

        if n_samples < 30:
            # 极小数据集：使用混合分类器（此时架构选择不生效）
            return HybridClassifier(use_pca=True)

        if n_samples < 100:
            input_size = Config.RESNET_INPUT_SIZE // 2
        else:
            input_size = Config.RESNET_INPUT_SIZE

        if architecture == 'resnet50':
            # 保留 Config 里原有的可调项，便于继续做基线实验
            learning_rate = Config.RESNET_LEARNING_RATE
            weight_decay = Config.RESNET_WEIGHT_DECAY
        else:
            preset = Config.architecture_preset(architecture)
            learning_rate = preset['lr']
            weight_decay = preset['weight_decay']

        return STMClassifierCNN(
            input_size=input_size,
            batch_size=min(32, max(8, n_samples // 10)),
            epochs=Config.MODEL_EPOCHS,
            architecture=architecture,
            freeze_backbone=Config.RESNET_FREEZE_BACKBONE,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            class_weighted_loss=Config.CLASS_WEIGHTED_LOSS,
        )
    
    def train(self, features: List, labels: List, verbose: bool = True,
              architecture: Optional[str] = None,
              progress_callback=None, cancel_check=None,
              binary: bool = False,
              binary_backend: Optional[str] = None) -> Tuple[bool, str]:
        """训练模型（architecture 为空时用 Config.MODEL_ARCHITECTURE）。

        progress_callback / cancel_check 仅对深度学习分类器生效
        （HybridClassifier 不支持），供界面显示训练进度与取消训练。

        binary=True 时按二元口径训练（labels 已由 AnnotationManager 合并成
        '好图片'/'坏图片'），训练结果保存到**独立的二元模型文件**，不会
        覆盖多分类模型。
        """
        if len(features) < Config.MIN_TRAINING_SAMPLES:
            return False, f"需要至少{Config.MIN_TRAINING_SAMPLES}个样本，当前只有{len(features)}个"

        architecture = architecture or Config.MODEL_ARCHITECTURE
        valid_keys = set(Config.available_architecture_keys()) | {'standard', 'light'}
        if architecture not in valid_keys:
            return False, (
                f"未知的模型架构: {architecture}；可选: "
                + ', '.join(sorted(valid_keys))
            )

        label_counts = Counter(labels)
        insufficient_classes = [
            f"{label}({count}张)"
            for label, count in label_counts.items()
            if count < 2
        ]
        if insufficient_classes:
            return False, (
                "以下类别样本不足2张，无法进行训练集/验证集分层划分: "
                + ", ".join(insufficient_classes)
                + "。请为每个类别至少标注2张图片后再训练。"
            )
        
        # 选择分类器
        backend = (binary_backend
                   or getattr(Config, 'BINARY_MODEL_BACKEND', 'gbdt')
                   ) if binary else None
        self.classifier = self.select_classifier(
            len(features), architecture, binary=binary,
            binary_backend=backend)
        if binary and backend == 'gbdt':
            print('[二元模式] 后端 = GBDT（HistGradientBoosting，特征向量直接建模，'
                  '与网络架构无关）。')
        elif binary:
            print(f'[二元模式] 后端 = CNN（'
                  f'{Config.architecture_display_name(architecture)}），'
                  f'论文对照实验用；GBDT 通常明显更优。')

        # 进度 / 取消透传（仅深度学习分类器支持）
        if isinstance(self.classifier, STMClassifierCNN):
            self.classifier.progress_callback = progress_callback
            self.classifier.cancel_check = cancel_check
        
        # 训练（深度学习分类器走 GPU 容错入口：cuDNN/显存错误自动降级重试）
        if isinstance(self.classifier, STMClassifierCNN):
            success, message = self.classifier.train_with_gpu_fallback(
                features, labels, verbose=verbose)
        else:
            success, message = self.classifier.train(features, labels, verbose=verbose)
        
        if success:
            self.is_trained = True
            self.architecture = architecture
            self.training_stats = {
                'n_samples': len(features),
                'n_features': len(features[0]) if features else 0,
                'binary': bool(binary),
                'model_type': (
                    getattr(self.classifier, 'model_architecture', 'cnn')
                    if isinstance(self.classifier, STMClassifierCNN)
                    else 'BinaryGBDT'
                    if isinstance(self.classifier, BinaryFeatureClassifier)
                    else 'Hybrid'
                ),
                'architecture': (
                    'GBDT (HistGradientBoosting)'
                    if isinstance(self.classifier, BinaryFeatureClassifier)
                    else architecture
                ),
            }
            self.save_model(binary=binary,
                            architecture=None if binary else architecture)

            # 训练报告：成功后自动输出 HTML 报告（生成失败不影响训练结果）
            report_path = None
            try:
                from utils.training_report import generate_training_report
                report_path = generate_training_report(
                    self.classifier, self.training_stats)
                self.training_stats['report_path'] = report_path
            except Exception as error:  # noqa: BLE001
                print(f'生成训练报告失败（不影响模型）: {error}')
            if report_path:
                message = message.rstrip() + f'\n\n📊 训练报告已保存: {report_path}'

            # 外部归档：把 HTML/JSON/论文图按模型分文件夹保存到
            # Config.EXTERNAL_REPORTS_DIR（如 benchmark/reports/paper_figures_swin/），
            # 每个模型文件夹只保留最近 REPORT_KEEP_RUNS 次运行。
            # 归档失败只打日志，不影响训练结果与本地报告。
            try:
                from utils.report_archive import archive_report, model_key_for
                archive_dir = archive_report(
                    model_key_for(binary, backend, architecture), report_path)
                self.training_stats['archive_dir'] = archive_dir
                message = message.rstrip() + f'\n📁 已归档到: {archive_dir}'
            except Exception as error:  # noqa: BLE001
                print(f'外部报告归档失败（不影响模型）: {error}')

        return success, message
    
    def predict(self, features: np.ndarray) -> Tuple[Optional[str], float]:
        """预测"""
        if not self.is_trained or self.classifier is None:
            return None, 0.0
        return self.classifier.predict(features)

    def predict_probabilities(self, features: np.ndarray) -> Dict[str, float]:
        """获取所有类别的预测概率。"""
        if not self.is_trained or self.classifier is None:
            return {}
        return self.classifier.predict_probabilities(features)
    
    def predict_batch(self, features_list: List) -> List[Tuple[str, float]]:
        """批量预测"""
        if not self.is_trained or self.classifier is None:
            return []
        return self.classifier.predict_batch(features_list)
    
    @staticmethod
    def _model_files(path_prefix: str) -> List[str]:
        """某模型路径前缀对应的全部落盘文件（含元数据）。"""
        return [
            f"{path_prefix}.pth",
            f"{path_prefix}_metadata.pkl",
            f"{path_prefix}.pkl",
            f"{path_prefix}.h5",
        ]

    def save_model(self, binary: bool = False, architecture: str = None):
        """保存模型到对应模式的文件（多分类 / 二元各自独立）。

        - 二元：GBDT(.pkl) / CNN(.pth) 两种后端共存，加载按修改时间取最新；
        - 多分类：每个架构独立存档（stm_classifier_<arch>.pth），切换架构
          时加载最新的那个，不同架构的训好的模型可以共存、来回对比。
        """
        if not self.classifier:
            return
        if binary or not architecture:
            path_prefix = Config.model_path_for_mode(binary)
        else:
            path_prefix = Config.model_path_for_arch(architecture)
        self.classifier.save_model(path_prefix)

    def load_model(self, binary: bool = False) -> bool:
        """加载对应模式已保存的模型。

        候选按优先级排列，任一加载成功即返回：
        - 二元：GBDT(.pkl) 与 CNN(.pth) 按文件修改时间取最新（两种后端共存，
          界面切换后端 / 对照实验时互不覆盖）
        - 多分类：各架构独立存档（stm_classifier_<arch>.pth），按修改时间
          取最新；遗留的共用 stm_classifier.pth 与混合 .pkl 作兜底
        """
        path_prefix = Config.model_path_for_mode(binary)
        pkl_path = f'{path_prefix}.pkl'
        pth_path = f'{path_prefix}.pth'
        pkl_exists = os.path.exists(pkl_path)
        pth_exists = os.path.exists(pth_path)

        # 二元模式：GBDT(.pkl) 与 CNN(.pth) 两种后端可共存，按修改时间
        # 优先加载最新的（后端切换不再互相覆盖）。
        if binary:
            candidates = []
            if pkl_exists:
                candidates.append((os.path.getmtime(pkl_path),
                                   BinaryFeatureClassifier, path_prefix))
            if pth_exists:
                candidates.append((os.path.getmtime(pth_path),
                                   STMClassifierCNN, path_prefix))
            candidates.sort(key=lambda item: item[0], reverse=True)
        else:
            # 多分类：收集所有架构存档（排除二元文件），最新的优先；
            # 遗留的共用 stm_classifier.pth 与混合 .pkl 作为兜底候选。
            import glob
            candidates = []
            seen = set()
            for pth in sorted(
                    glob.glob(os.path.join(Config.MODEL_DIR,
                                           f'{Config.MODEL_NAME}_*.pth')),
                    key=os.path.getmtime, reverse=True):
                base = os.path.basename(pth)
                if base.startswith(Config.BINARY_MODEL_NAME):
                    continue                      # 二元 CNN 模型，不属于多分类
                prefix = pth[:-4]
                candidates.append((os.path.getmtime(pth),
                                   STMClassifierCNN, prefix))
                seen.add(prefix)
            if pth_exists and path_prefix not in seen:
                candidates.append((os.path.getmtime(pth_path),
                                   STMClassifierCNN, path_prefix))
            if pkl_exists:
                candidates.append((0.0, HybridClassifier, path_prefix))

        for _mtime, factory, prefix in candidates:
            classifier = factory()
            if classifier.load_model(prefix):
                self.classifier = classifier
                self.is_trained = True
                return True

        return False

    def has_model(self, binary: bool = False) -> bool:
        """对应模式是否已有落盘的模型文件（含各架构 / 各后端存档）。"""
        path_prefix = Config.model_path_for_mode(binary)
        if (os.path.exists(f"{path_prefix}.pth")
                or os.path.exists(f"{path_prefix}.pkl")):
            return True
        if binary:
            return False
        # 多分类：任一架构存档（stm_classifier_<arch>.pth）存在即算有模型
        for pth in glob.glob(os.path.join(
                Config.MODEL_DIR, f'{Config.MODEL_NAME}_*.pth')):
            if not os.path.basename(pth).startswith(Config.BINARY_MODEL_NAME):
                return True
        return False

    def delete_model(self) -> Tuple[bool, str]:
        """删除已保存的模型文件并清空当前模型状态。

        两种模式（多分类 / 二元）的模型一并删除——界面上"删除模型"
        的语义是清空全部已训练成果，留下另一种模式的旧模型反而会让
        切换模式时"莫名其妙加载出一个旧模型"。
        """
        # 所有 stm_classifier* 模型文件：多分类各架构存档 + 二元两种后端
        model_files = []
        for path in glob.glob(os.path.join(Config.MODEL_DIR,
                                           f'{Config.MODEL_NAME}*')):
            if path.endswith(('.pth', '.pkl', '.h5', '_metadata.pkl')):
                model_files.append(path)
        deleted_files = []

        try:
            for file_path in model_files:
                if os.path.exists(file_path):
                    os.remove(file_path)
                    deleted_files.append(file_path)
        except OSError as error:
            return False, f"删除模型文件失败: {error}"

        self.classifier = None
        self.is_trained = False
        self.training_stats = {}

        if deleted_files:
            return True, "模型数据已删除"
        return True, "未找到已保存的模型数据"
    
    def get_training_summary(self) -> str:
        """获取训练摘要"""
        if self.classifier:
            return self.classifier.get_training_summary()
        return "模型未训练"