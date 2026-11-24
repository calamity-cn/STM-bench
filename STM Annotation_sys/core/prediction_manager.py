# core/prediction_manager.py
import numpy as np
from typing import List, Tuple, Optional
from config import Config
from utils.feature_extractor import FeatureExtractor
from core.training_manager import TrainingManager

class PredictionManager:
    """预测管理器"""
    
    def __init__(self):
        self.training_manager = TrainingManager()
        self.feature_extractor = FeatureExtractor()
        self.load_model()
    
    def load_model(self):
        """加载模型"""
        self.training_manager.load_model()
    
    def predict_from_json(self, json_data: dict, image_path: str = None) -> Tuple[Optional[str], float]:
        """从JSON数据预测"""
        features = self.feature_extractor.extract_features(json_data, image_path)
        if features is None:
            return None, 0.0
        return self.training_manager.predict(features)
    
    def predict_batch(self, json_data_list: List[dict], image_paths: List[str] = None) -> List[Tuple[str, float]]:
        """批量预测"""
        features_list = []
        for index, json_data in enumerate(json_data_list):
            image_path = image_paths[index] if image_paths and index < len(image_paths) else None
            features = self.feature_extractor.extract_features(json_data, image_path)
            if features is not None:
                features_list.append(features)
        
        if not features_list:
            return []
        
        return self.training_manager.predict_batch(features_list)
    
    def is_ready(self) -> bool:
        """检查模型是否就绪"""
        return self.training_manager.is_trained