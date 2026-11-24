# scripts/batch_process.py
"""
批量处理脚本 - 用于大规模STM图像处理
支持批量特征提取、批量预测、批量标注等功能
"""
import sys
import os
import json
import time
import argparse
from datetime import datetime
from typing import List, Dict, Tuple, Optional
import numpy as np
from tqdm import tqdm

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from utils.data_loader import DataLoader
from utils.feature_extractor import FeatureExtractor
from utils.batch_processor import BatchProcessor
from core.annotation_manager import AnnotationManager
from core.training_manager import TrainingManager
from core.auto_labeler import AutoLabeler
from core.prediction_manager import PredictionManager


class BatchProcessorScript:
    """批量处理脚本类"""
    
    def __init__(self):
        self.data_loader = DataLoader()
        self.feature_extractor = FeatureExtractor()
        self.annotation_manager = AnnotationManager()
        self.training_manager = TrainingManager()
        self.prediction_manager = PredictionManager()
        self.batch_processor = BatchProcessor(batch_size=100)
        
    def extract_all_features(self, output_file: str = None, force_update: bool = False):
        """
        提取所有图片的特征
        
        Args:
            output_file: 输出文件路径
            force_update: 是否强制更新
        """
        print(f"\n{'='*60}")
        print(f"批量特征提取")
        print(f"{'='*60}")
        
        # 获取所有图片
        image_files = self.data_loader.load_image_file_list()
        total = len(image_files)
        print(f"总图片数: {total}")
        
        # 检查已有的特征文件
        feature_file = output_file or os.path.join(Config.DATA_DIR, 'all_features.npy')
        label_file = os.path.join(Config.DATA_DIR, 'all_labels.npy')
        
        if os.path.exists(feature_file) and not force_update:
            print(f"特征文件已存在: {feature_file}")
            confirm = input("是否覆盖? (y/n): ")
            if confirm.lower() != 'y':
                print("取消操作")
                return
        
        # 批量提取特征
        features = []
        json_files = []
        failed_files = []
        
        print("\n开始提取特征...")
        start_time = time.time()
        
        for img_file in tqdm(image_files, desc="提取特征"):
            json_file = self.data_loader.find_matching_json(img_file)
            if json_file:
                json_data = self.data_loader.load_json_data(json_file)
                if json_data:
                    feat = self.feature_extractor.extract_features(
                        json_data,
                        self.data_loader.find_image_path(img_file)
                        or os.path.join(self.data_loader.image_dir, img_file)
                    )
                    if feat is not None:
                        features.append(feat)
                        json_files.append(json_file)
                        continue
            
            failed_files.append(img_file)
        
        elapsed = time.time() - start_time
        
        # 保存特征
        if features:
            features_array = np.array(features)
            np.save(feature_file, features_array)
            np.save(label_file, np.array(json_files))
            
            print(f"\n特征提取完成!")
            print(f"  成功: {len(features)} 张")
            print(f"  失败: {len(failed_files)} 张")
            print(f"  用时: {elapsed:.2f} 秒")
            print(f"  特征维度: {features_array.shape[1]}")
            print(f"  保存位置: {feature_file}")
        else:
            print("没有提取到任何特征")
        
        # 保存失败列表
        if failed_files:
            failed_file = os.path.join(Config.DATA_DIR, 'failed_files.json')
            with open(failed_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'timestamp': datetime.now().isoformat(),
                    'total': len(failed_files),
                    'files': failed_files
                }, f, indent=2, ensure_ascii=False)
            print(f"失败列表已保存: {failed_file}")
    
    def batch_predict(self, input_dir: str = None, output_file: str = None, 
                      confidence_threshold: float = 0.8):
        """
        批量预测图片分类
        
        Args:
            input_dir: 输入目录
            output_file: 输出文件
            confidence_threshold: 置信度阈值
        """
        print(f"\n{'='*60}")
        print(f"批量预测")
        print(f"{'='*60}")
        
        # 检查模型是否已训练
        if not self.prediction_manager.is_ready():
            print("警告: 模型未训练，尝试加载模型...")
            if not self.training_manager.load_model():
                print("错误: 没有找到训练好的模型，请先训练模型")
                return
        
        # 获取需要预测的图片
        if input_dir:
            temp_loader = DataLoader()
            temp_loader.image_dir = input_dir
            image_files = temp_loader.load_image_file_list()
        else:
            image_files = self.data_loader.load_image_file_list()
        
        print(f"需要预测的图片数: {len(image_files)}")
        
        # 批量预测
        results = []
        start_time = time.time()
        
        for img_file in tqdm(image_files, desc="预测"):
            json_file = self.data_loader.find_matching_json(img_file)
            if json_file:
                json_data = self.data_loader.load_json_data(json_file)
                if json_data:
                    active_loader = temp_loader if input_dir else self.data_loader
                    img_path = (active_loader.find_image_path(img_file)
                                or os.path.join(active_loader.image_dir, img_file))
                    prediction, confidence = self.prediction_manager.predict_from_json(
                        json_data, img_path
                    )
                    if prediction:
                        results.append({
                            'image': img_file,
                            'json': json_file,
                            'prediction': prediction,
                            'confidence': confidence,
                            'auto_label': confidence >= confidence_threshold
                        })
        
        elapsed = time.time() - start_time
        
        # 保存结果
        output_file = output_file or os.path.join(Config.DATA_DIR, 'batch_predictions.json')
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump({
                'timestamp': datetime.now().isoformat(),
                'total': len(results),
                'confidence_threshold': confidence_threshold,
                'results': results
            }, f, indent=2, ensure_ascii=False)
        
        # 统计信息
        auto_labeled = sum(1 for r in results if r['auto_label'])
        high_conf = sum(1 for r in results if r['confidence'] >= confidence_threshold)
        
        print(f"\n预测完成!")
        print(f"  总数: {len(results)}")
        print(f"  高置信度: {high_conf}")
        print(f"  可自动标注: {auto_labeled}")
        print(f"  用时: {elapsed:.2f} 秒")
        print(f"  结果保存: {output_file}")
        
        # 可选：自动保存高置信度标注
        auto_save = input("\n是否自动保存高置信度标注? (y/n): ")
        if auto_save.lower() == 'y':
            self._save_predictions_as_annotations(results, confidence_threshold)
    
    def _save_predictions_as_annotations(self, results: List[Dict], threshold: float):
        """将预测结果保存为标注"""
        saved_count = 0
        for r in results:
            if r['confidence'] >= threshold:
                prediction = r['prediction']
                if prediction == '好图片':
                    label = '好图片'
                    bad_categories = []
                else:
                    label = '坏图片'
                    bad_categories = [prediction]
                
                self.annotation_manager.save_annotation(
                    r['image'], 
                    label, 
                    bad_categories
                )
                saved_count += 1
        
        print(f"已保存 {saved_count} 个标注")
    
    def batch_export_training_data(self, output_dir: str = None):
        """
        批量导出训练数据
        
        Args:
            output_dir: 输出目录
        """
        print(f"\n{'='*60}")
        print(f"导出训练数据")
        print(f"{'='*60}")
        
        # 获取训练数据
        features, labels = self.annotation_manager.get_training_data()
        
        if not features:
            print("没有训练数据")
            return
        
        output_dir = output_dir or os.path.join(Config.DATA_DIR, 'training_data')
        os.makedirs(output_dir, exist_ok=True)
        
        # 转换为numpy数组
        X = np.array(features)
        y = np.array(labels)
        
        # 保存数据
        np.save(os.path.join(output_dir, 'X_train.npy'), X)
        np.save(os.path.join(output_dir, 'y_train.npy'), y)
        
        # 保存标签编码器信息
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        le.fit(labels)
        
        with open(os.path.join(output_dir, 'label_encoder.pkl'), 'wb') as f:
            import pickle
            pickle.dump(le, f)
        
        # 保存特征名称
        feature_names = self.feature_extractor.get_feature_names()
        with open(os.path.join(output_dir, 'feature_names.json'), 'w', encoding='utf-8') as f:
            json.dump(feature_names, f, indent=2, ensure_ascii=False)
        
        print(f"训练数据导出完成!")
        print(f"  样本数: {len(features)}")
        print(f"  特征维度: {X.shape[1]}")
        print(f"  类别数: {len(set(labels))}")
        print(f"  输出目录: {output_dir}")
        
        # 显示类别分布
        from collections import Counter
        print(f"\n类别分布:")
        for label, count in Counter(labels).items():
            print(f"  {label}: {count} ({count/len(labels)*100:.1f}%)")
    
    def analyze_dataset(self):
        """
        分析数据集统计信息
        """
        print(f"\n{'='*60}")
        print(f"数据集分析")
        print(f"{'='*60}")
        
        # 1. 文件统计
        image_files = self.data_loader.load_image_file_list()
        json_files = self.data_loader.load_json_file_list()
        
        print(f"\n文件统计:")
        print(f"  图片总数: {len(image_files)}")
        print(f"  JSON总数: {len(json_files)}")
        
        # 2. 匹配统计
        mapping_stats = self.data_loader.get_mapping_statistics()
        print(f"\n匹配统计:")
        print(f"  匹配JSON: {mapping_stats['matched_jsons']}")
        print(f"  未匹配: {mapping_stats['unmatched']}")
        print(f"  匹配率: {mapping_stats['match_rate']:.1%}")
        
        # 3. 标注统计
        ann_stats = self.annotation_manager.get_statistics()
        print(f"\n标注统计:")
        print(f"  已标注: {ann_stats['total']}")
        print(f"  好图片: {ann_stats['good']}")
        print(f"  坏图片: {ann_stats['bad']}")
        print(f"  标注率: {ann_stats['annotation_rate']}")
        
        # 4. 坏图片类别分布
        if ann_stats['bad_categories']:
            print(f"\n坏图片类别分布:")
            for cat, count in sorted(ann_stats['bad_categories'].items(), key=lambda x: x[1], reverse=True):
                print(f"  {cat}: {count}")
        
        # 5. 训练数据统计
        features, labels = self.annotation_manager.get_training_data()
        if features:
            from collections import Counter
            print(f"\n训练数据统计:")
            print(f"  可用样本: {len(features)}")
            print(f"  特征维度: {len(features[0])}")
            print(f"  类别分布:")
            for label, count in Counter(labels).items():
                print(f"    {label}: {count} ({count/len(labels)*100:.1f}%)")
    
    def batch_annotate_by_pattern(self, pattern: str, label: str, 
                                  bad_categories: List[str] = None):
        """
        根据文件名模式批量标注
        
        Args:
            pattern: 文件名匹配模式
            label: 标注标签 ('好图片' 或 '坏图片')
            bad_categories: 坏图片的具体问题列表
        """
        print(f"\n{'='*60}")
        print(f"批量标注（按文件名模式）")
        print(f"{'='*60}")
        
        image_files = self.data_loader.load_image_file_list()
        
        matched = [f for f in image_files if pattern.lower() in f.lower()]
        
        if not matched:
            print(f"未找到匹配 '{pattern}' 的文件")
            return
        
        print(f"找到 {len(matched)} 个匹配文件")
        print(f"将标注为: {label}")
        if bad_categories:
            print(f"坏图片类别: {', '.join(bad_categories)}")
        
        confirm = input("确认执行? (y/n): ")
        if confirm.lower() != 'y':
            print("取消操作")
            return
        
        # 执行批量标注
        count = 0
        for img_file in tqdm(matched, desc="标注"):
            self.annotation_manager.save_annotation(
                img_file, 
                label, 
                bad_categories or []
            )
            count += 1
        
        print(f"批量标注完成! 共标注 {count} 张图片")
    
    def export_annotations_summary(self, output_file: str = None):
        """
        导出标注摘要报告
        
        Args:
            output_file: 输出文件路径
        """
        print(f"\n{'='*60}")
        print(f"导出标注摘要")
        print(f"{'='*60}")
        
        stats = self.annotation_manager.get_statistics()
        
        output_file = output_file or os.path.join(Config.DATA_DIR, 'annotations_summary.json')
        
        # 获取所有标注详情
        annotations_detail = []
        # 含归档子目录（good/、useless/、bad/<类别>/）：只列顶层会漏掉
        # 已归档图片的标注，摘要报告少算一大半。
        image_files = [name for name, _path in self.data_loader.iter_image_files()]
        for img_file in image_files:
            ann = self.annotation_manager.get_annotation(img_file)
            if ann:
                ann_detail = {
                    'image': img_file,
                    'label': ann.get('label'),
                    'bad_categories': ann.get('bad_categories', []),
                    'timestamp': ann.get('timestamp')
                }
                annotations_detail.append(ann_detail)
        
        # 保存报告
        report = {
            'timestamp': datetime.now().isoformat(),
            'statistics': stats,
            'annotations': annotations_detail
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"标注摘要已导出: {output_file}")
        print(f"  总标注: {stats['total']}")
        print(f"  好图片: {stats['good']}")
        print(f"  坏图片: {stats['bad']}")


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(description='STM图像批量处理工具')
    parser.add_argument('--action', type=str, required=True,
                       choices=['extract', 'predict', 'export', 'analyze', 'annotate', 'summary'],
                       help='操作类型')
    parser.add_argument('--output', type=str, help='输出文件路径')
    parser.add_argument('--input', type=str, help='输入目录路径')
    parser.add_argument('--threshold', type=float, default=0.8,
                       help='置信度阈值 (默认: 0.8)')
    parser.add_argument('--pattern', type=str, help='文件名匹配模式')
    parser.add_argument('--label', type=str, choices=['好图片', '坏图片'],
                       help='标注标签')
    parser.add_argument('--categories', nargs='+', 
                       choices=['仪器故障', '噪音过大', '针尖问题', '扫描参数不当', 
                               '样品污染', '热漂移', '电子干扰', '分辨率不足',
                               '扫描线失真', '图像模糊', '对比度问题', '其他问题'],
                       help='坏图片具体问题（多个）')
    parser.add_argument('--force', action='store_true',
                       help='强制覆盖已有文件')
    
    args = parser.parse_args()
    
    # 创建处理器
    processor = BatchProcessorScript()
    
    # 执行操作
    if args.action == 'extract':
        processor.extract_all_features(args.output, args.force)
    
    elif args.action == 'predict':
        processor.batch_predict(args.input, args.output, args.threshold)
    
    elif args.action == 'export':
        processor.batch_export_training_data(args.output)
    
    elif args.action == 'analyze':
        processor.analyze_dataset()
    
    elif args.action == 'annotate':
        if not args.pattern or not args.label:
            print("错误: 需要 --pattern 和 --label 参数")
            return
        processor.batch_annotate_by_pattern(args.pattern, args.label, args.categories)
    
    elif args.action == 'summary':
        processor.export_annotations_summary(args.output)
    
    else:
        print("未知操作")


if __name__ == '__main__':
    main()