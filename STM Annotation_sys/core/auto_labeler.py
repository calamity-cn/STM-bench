# core/auto_labeler.py
import os
import json
import shutil
import numpy as np
from typing import List, Dict, Tuple, Optional
from datetime import datetime
import random
from tqdm import tqdm

from config import Config
from utils.data_loader import DataLoader
from utils.batch_processor import BatchProcessor
from core.training_manager import TrainingManager
from core.annotation_manager import AnnotationManager

class AutoLabeler:
    """自动标注器 - 支持随机选择"""
    
    def __init__(self):
        self.data_loader = DataLoader()
        self.annotation_manager = AnnotationManager()
        self.training_manager = TrainingManager()
        self.batch_processor = BatchProcessor(batch_size=50)
        
        self.stats = {
            'manually_labeled': 0,
            'auto_labeled': 0,
            'failed': 0,
            'confident_predictions': 0,
            'uncertain_predictions': 0,
            'random_selected': 0
        }
        self.classification_results = {}
    
    def get_random_images_for_labeling(self, count: int, seed: int = None) -> List[Dict]:
        """获取随机图片用于标注"""
        already_labeled = set(self.annotation_manager.annotations.keys())
        all_valid_images = self.data_loader.get_random_images_with_json(count=999999)
        unlabeled_images = [item for item in all_valid_images 
                           if item['image_filename'] not in already_labeled]
        
        if not unlabeled_images:
            print("所有图片已标注完成!")
            return []
        
        if seed is not None:
            random.seed(seed)
        
        if count >= len(unlabeled_images):
            selected = unlabeled_images.copy()
        else:
            selected = random.sample(unlabeled_images, count)
        
        self.stats['random_selected'] = len(selected)
        return selected
    
    def semi_supervised_learning(self, 
                                 manual_count: int = 500,
                                 confidence_threshold: float = 0.8,
                                 auto_process_all: bool = True,
                                 random_seed: int = 42) -> Dict:
        """半监督学习主流程"""
        print(f"\n{'='*60}")
        print(f"开始半监督学习流程 (随机选择模式)")
        print(f"{'='*60}")
        print(f"手动标注目标: {manual_count} 张")
        print(f"随机种子: {random_seed}")
        print(f"置信度阈值: {confidence_threshold:.0%}")
        print(f"{'='*60}\n")
        
        manual_images = self.get_random_images_for_labeling(manual_count, random_seed)
        
        if not manual_images:
            print("没有未标注的图片!")
            return self.get_summary()
        
        print(f"\n已选择 {len(manual_images)} 张图片进行手动标注")
        
        mapping_stats = self.data_loader.get_mapping_statistics()
        print(f"\n数据统计:")
        print(f"  总图片数: {mapping_stats['total_images']}")
        print(f"  匹配JSON: {mapping_stats['matched_jsons']}")
        print(f"  匹配率: {mapping_stats['match_rate']:.1%}")
        
        print(f"\n请在界面中标注这 {len(manual_images)} 张随机选择的图片")
        self._save_random_selection(manual_images)
        
        input("\n按 Enter 键继续...")
        
        self._wait_for_manual_labeling(len(manual_images))
        
        print("\n开始训练模型...")
        success, message = self._train_model()
        if not success:
            print(f"训练失败: {message}")
            return self.get_summary()
        
        print(f"训练成功! {message}")
        
        if auto_process_all:
            print("\n开始自动标注剩余图片...")
            self._auto_label_remaining(confidence_threshold)
        
        return self.get_summary()

    def auto_label_from_existing_annotations(self,
                                             confidence_threshold: float = 0.8) -> Dict:
        """使用现有标注训练模型，并自动标注其余图片"""
        annotated_count = len(self.annotation_manager.annotations)
        self.stats['manually_labeled'] = annotated_count

        success, message = self._train_model()
        if not success:
            print(f"训练失败: {message}")
            return self.get_summary()

        self._auto_label_remaining(confidence_threshold)
        return self.get_summary()
    
    def _save_random_selection(self, selected_images: List[Dict]):
        """保存随机选择的图片列表"""
        selection_file = os.path.join(Config.DATA_DIR, 'random_selection.json')
        data = {
            'timestamp': datetime.now().isoformat(),
            'total_selected': len(selected_images),
            'images': [
                {
                    'image': item['image_filename'],
                    'json': item['json_filename'],
                    'annotated': item.get('is_annotated', False)
                }
                for item in selected_images
            ]
        }
        with open(selection_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"随机选择列表已保存: {selection_file}")
    
    def _wait_for_manual_labeling(self, target_count: int):
        """等待用户手动标注"""
        print(f"\n请标注随机选择的 {target_count} 张图片")
        current_labeled = len(self.annotation_manager.annotations.keys())
        while current_labeled < target_count:
            print(f"\n当前已标注: {current_labeled}/{target_count}")
            choice = input("按 Enter 键检查进度，或输入 'q' 退出: ")
            if choice.lower() == 'q':
                break
            self.annotation_manager.load_all_annotations()
            current_labeled = len(self.annotation_manager.annotations.keys())
        
        self.stats['manually_labeled'] = current_labeled
        print(f"\n标注完成! 共标注 {current_labeled} 张")
    
    def _train_model(self) -> Tuple[bool, str]:
        """训练模型"""
        features, labels = self.annotation_manager.get_training_data()
        if len(features) < Config.MIN_TRAINING_SAMPLES:
            return False, f"样本不足: {len(features)} < {Config.MIN_TRAINING_SAMPLES}"
        return self.training_manager.train(features, labels, verbose=True)
    
    def _auto_label_remaining(self, confidence_threshold: float = 0.8):
        """自动标注剩余图片"""
        self.classification_results = {}
        # 含已归档图片（good/、bad/<类别>/），避免归档后被当成"未标注"重复处理
        all_images = [name for name, _path in self.data_loader.iter_image_files()]
        already_labeled = list(self.annotation_manager.annotations.keys())
        unlabeled = [img for img in all_images if img not in already_labeled]
        
        if not unlabeled:
            print("所有图片已标注!")
            return
        
        print(f"需要自动标注: {len(unlabeled)} 张图片")
        
        for img_file in tqdm(unlabeled, desc="自动标注"):
            result = self._predict_and_label(img_file, confidence_threshold)
            if result['status'] == 'success':
                self.classification_results[img_file] = (
                    result['prediction']
                    if result['confidence'] >= confidence_threshold else '不确定'
                )
            if result['status'] == 'success':
                self.stats['auto_labeled'] += 1
                if result['confidence'] >= confidence_threshold:
                    self.stats['confident_predictions'] += 1
                else:
                    self.stats['uncertain_predictions'] += 1
            else:
                self.stats['failed'] += 1
        
        print(f"\n自动标注完成!")
        print(f"  成功: {self.stats['auto_labeled']} 张")
        print(f"  失败: {self.stats['failed']} 张")
        self._organize_classified_images()

    def _organize_classified_images(self):
        """将已确定分类的图片移动到 good 或 bad 目录。"""
        for image_filename, prediction in self.classification_results.items():
            if prediction == '不确定':
                continue

            source_path = os.path.join(Config.IMAGE_DIR, image_filename)
            if not os.path.isfile(source_path):
                # 已归档的图片用统一解析器定位，避免漏判
                source_path = self.data_loader.find_image_path(image_filename)
            if not source_path or not os.path.isfile(source_path):
                continue

            target_dir = (
                Config.GOOD_IMAGE_DIR
                if prediction == '好图片' else Config.BAD_IMAGE_DIR
            )
            os.makedirs(target_dir, exist_ok=True)
            target_path = os.path.join(target_dir, image_filename)
            shutil.copy2(source_path, target_path)

        print(
            f"图片分类归档完成: 好图片 {sum(1 for p in self.classification_results.values() if p == '好图片')} 张, "
            f"坏图片 {sum(1 for p in self.classification_results.values() if p != '好图片' and p != '不确定')} 张, "
            f"不确定 {sum(1 for p in self.classification_results.values() if p == '不确定')} 张"
        )
    
    def _predict_and_label(self, image_filename: str,
                          confidence_threshold: float) -> Dict:
        """预测并标注单张图片"""
        result = {
            'image': image_filename,
            'status': 'failed',
            'prediction': None,
            'confidence': 0.0
        }

        prediction, confidence, status = self._predict_image(image_filename)
        result['prediction'] = prediction
        result['confidence'] = confidence
        result['status'] = status
        if status != 'success':
            return result

        label, bad_categories = self.prediction_to_label(
            prediction, confidence, confidence_threshold)
        self.annotation_manager.save_annotation(
            image_filename, label, bad_categories
        )
        return result

    def _predict_image(self, image_filename: str) -> Tuple[Optional[str], float, str]:
        """对单张图片做特征提取 + 模型预测（不写任何标注）。

        返回 (预测类别, 置信度, 状态)；状态为 'success' 时前两项有效。
        """
        try:
            json_file = self.data_loader.find_matching_json(image_filename)
            if not json_file:
                return None, 0.0, 'no_json'

            json_data = self.data_loader.load_json_data(json_file)
            if not json_data:
                return None, 0.0, 'json_error'

            from utils.feature_extractor import FeatureExtractor
            extractor = FeatureExtractor()
            features = extractor.extract_features(
                json_data,
                self.data_loader.find_image_path(image_filename)
                or os.path.join(Config.IMAGE_DIR, image_filename)
            )

            if features is None:
                return None, 0.0, 'feature_error'

            prediction, confidence = self.training_manager.predict(features)

            if prediction is None:
                return None, 0.0, 'prediction_error'

            return prediction, float(confidence), 'success'
        except Exception as e:  # noqa: BLE001 - 单张失败不影响整体
            return None, 0.0, f'error: {str(e)}'

    @staticmethod
    def prediction_to_label(prediction: str, confidence: float,
                            confidence_threshold: float) -> Tuple[str, List[str]]:
        """把模型预测转成 (主标签, bad_categories)。

        与手动标注的口径一致：坏图片的主标签就是具体问题
        （如"图像模糊"），而不是笼统的"坏图片"。
        """
        if confidence >= confidence_threshold and prediction == '好图片':
            return '好图片', []
        if confidence >= confidence_threshold and prediction != '不确定':
            return prediction, [prediction]
        return '不确定', []

    def collect_predictions(self, confidence_threshold: float = 0.65,
                            progress_callback=None) -> List[Dict]:
        """训练模型并预测所有未标注图片——**不保存任何标注**。

        预测结果交由界面的人工复核窗口逐张确认：复核"正确"才真正
        保存标注，"错误"则保持未标注状态。

        返回列表，每项:
            {'image', 'status', 'prediction', 'confidence',
             'label', 'bad_categories'}
        status != 'success' 的项没有 label（训练失败时返回单条
        train_failed 结果）。
        """
        # 1) 用现有标注训练模型
        success, message = self._train_model()
        if not success:
            return [{'status': 'train_failed', 'message': message,
                     'image': None, 'prediction': None,
                     'confidence': 0.0, 'label': None, 'bad_categories': []}]

        # 2) 找出所有未标注图片（含已归档目录）
        all_images = [name for name, _path in self.data_loader.iter_image_files()]
        already_labeled = set(self.annotation_manager.annotations.keys())
        unlabeled = [img for img in all_images if img not in already_labeled]

        results: List[Dict] = []
        total = len(unlabeled)
        for done, img_file in enumerate(unlabeled, 1):
            if progress_callback is not None:
                progress_callback(done, total, img_file)

            prediction, confidence, status = self._predict_image(img_file)
            if status == 'success':
                label, bad_categories = self.prediction_to_label(
                    prediction, confidence, confidence_threshold)
                results.append({
                    'image': img_file,
                    'status': 'success',
                    'prediction': prediction,
                    'confidence': confidence,
                    'label': label,
                    'bad_categories': bad_categories,
                })
            else:
                results.append({
                    'image': img_file,
                    'status': status,
                    'prediction': prediction,
                    'confidence': confidence,
                    'label': None,
                    'bad_categories': [],
                })

        self.stats['auto_labeled'] = sum(
            1 for r in results if r['status'] == 'success')
        self.stats['failed'] = total - self.stats['auto_labeled']
        return results
    
    def get_summary(self) -> Dict:
        """获取处理摘要"""
        # 递归口径：含已归档子目录（good/、bad/<类别>/）里的图片
        total_images = len(list(self.data_loader.iter_image_files()))
        annotated = len(self.annotation_manager.annotations.keys())
        
        return {
            'total_images': total_images,
            'annotated': annotated,
            'remaining': total_images - annotated,
            'manual_labeled': self.stats['manually_labeled'],
            'auto_labeled': self.stats['auto_labeled'],
            'failed': self.stats['failed'],
            'confident_predictions': self.stats['confident_predictions'],
            'uncertain_predictions': self.stats['uncertain_predictions'],
            'random_selected': self.stats['random_selected'],
            'annotation_rate': f"{annotated}/{total_images} ({annotated/total_images*100:.1f}%)"
        }