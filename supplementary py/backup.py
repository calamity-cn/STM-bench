# models/stm_classifier.py
"""
使用scikit-learn的STM分类器 - 完全替代TensorFlow版本
无需安装TensorFlow，只需scikit-learn
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from sklearn.decomposition import PCA
import pickle
from typing import Tuple, Optional, List, Dict
import os
import json
from datetime import datetime

class STMClassifierLarge:
    """STM图像分类器 - 使用scikit-learn实现"""
    
    def __init__(self, model_type='random_forest', **kwargs):
        self.model_type = model_type
        self.model_params = kwargs
        self.model = None
        self.scaler = StandardScaler()
        self.pca = None
        self.label_encoder = LabelEncoder()
        self.feature_names = []
        self.is_trained = False
        self.training_history = None
        self.class_names = ['好图片', '仪器故障', '噪音过大', '针尖问题', '其他问题']
        
        # 数据处理参数
        self.batch_size = kwargs.get('batch_size', 32)
        self.validation_split = kwargs.get('validation_split', 0.2)
        self.n_jobs = kwargs.get('n_jobs', -1)
        
        # PCA参数
        self.use_pca = kwargs.get('use_pca', True)
        self.pca_components = kwargs.get('pca_components', 0.95)
    
    def build_model(self, input_dim: int):
        """构建scikit-learn模型"""
        if self.model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                random_state=42,
                n_jobs=self.n_jobs,
                class_weight='balanced'
            )
        elif self.model_type == 'gradient_boosting':
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
        elif self.model_type == 'svm':
            self.model = SVC(
                C=1.0,
                kernel='rbf',
                gamma='scale',
                probability=True,
                random_state=42,
                class_weight='balanced'
            )
        elif self.model_type == 'mlp':
            self.model = MLPClassifier(
                hidden_layer_sizes=(100, 50, 25),
                activation='relu',
                solver='adam',
                max_iter=300,
                random_state=42,
                early_stopping=True,
                validation_fraction=0.2
            )
        else:  # random_forest 默认
            self.model = RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                random_state=42,
                n_jobs=self.n_jobs,
                class_weight='balanced'
            )
        
        return self.model
    
    def train(self, features_list: List, labels_list: List, 
              verbose: int = 1) -> Tuple[bool, str]:
        """训练模型"""
        if len(features_list) < 10:
            return False, f"需要至少10个样本才能训练，当前只有{len(features_list)}个"
        
        print(f"开始训练，数据集大小: {len(features_list)}")
        
        # 准备数据
        X = np.array(features_list)
        y = self.label_encoder.fit_transform(labels_list)
        
        # 标准化
        X_scaled = self.scaler.fit_transform(X)
        
        # PCA降维
        if self.use_pca and X.shape[1] > 10:
            self.pca = PCA(n_components=self.pca_components)
            X_scaled = self.pca.fit_transform(X_scaled)
            print(f"PCA降维: {X.shape[1]} -> {X_scaled.shape[1]} 特征")
        
        # 保存特征名称
        self.feature_names = [f'feature_{i}' for i in range(X_scaled.shape[1])]
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=self.validation_split, 
            random_state=42, stratify=y
        )
        
        print(f"训练集: {len(X_train)}, 测试集: {len(X_test)}")
        
        # 构建模型
        self.build_model(X_scaled.shape[1])
        
        # 训练
        self.model.fit(X_train, y_train)
        
        self.is_trained = True
        
        # 评估
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # 保存训练历史
        self.training_history = {
            'accuracy': accuracy,
            'n_samples': len(features_list),
            'n_features': X_scaled.shape[1]
        }
        
        # 生成报告
        report = classification_report(y_test, y_pred, zero_division=0)
        
        return True, f"训练完成! 准确率: {accuracy:.2%}\n\n{report}"
    
    def predict(self, features: np.ndarray) -> Tuple[Optional[str], float]:
        """预测单张图片"""
        if not self.is_trained or self.model is None:
            return None, 0.0
        
        features_array = np.array([features])
        features_scaled = self.scaler.transform(features_array)
        
        if self.pca is not None:
            features_scaled = self.pca.transform(features_scaled)
        
        # 获取预测
        predictions = self.model.predict(features_scaled)
        
        # 获取概率
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(features_scaled)
            confidence = np.max(probabilities[0])
        else:
            confidence = 1.0
        
        predicted_class = predictions[0]
        class_name = self.label_encoder.inverse_transform([predicted_class])[0]
        
        return class_name, float(confidence)
    
    def predict_batch(self, features_list: List, batch_size: int = 100) -> List[Tuple[str, float]]:
        """批量预测"""
        if not self.is_trained or self.model is None:
            return []
        
        X = np.array(features_list)
        X_scaled = self.scaler.transform(X)
        
        if self.pca is not None:
            X_scaled = self.pca.transform(X_scaled)
        
        predictions = self.model.predict(X_scaled)
        
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(X_scaled)
            confidences = np.max(probabilities, axis=1)
        else:
            confidences = np.ones(len(predictions))
        
        results = []
        for pred, conf in zip(predictions, confidences):
            class_name = self.label_encoder.inverse_transform([pred])[0]
            results.append((class_name, float(conf)))
        
        return results
    
    def save_model(self, filepath: str) -> bool:
        """保存模型"""
        if self.model is None:
            return False
        
        try:
            os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
            
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'pca': self.pca,
                'label_encoder': self.label_encoder,
                'feature_names': self.feature_names,
                'model_type': self.model_type,
                'class_names': self.class_names,
                'training_history': self.training_history,
                'model_params': self.model_params,
                'use_pca': self.use_pca,
                'pca_components': self.pca_components,
                'timestamp': datetime.now().isoformat()
            }
            
            with open(f'{filepath}.pkl', 'wb') as f:
                pickle.dump(model_data, f)
            
            # 保存为JSON格式（便于查看）
            metadata = {
                'model_type': self.model_type,
                'class_names': self.class_names,
                'n_features': len(self.feature_names),
                'n_classes': len(self.class_names),
                'timestamp': datetime.now().isoformat(),
                'is_trained': self.is_trained
            }
            with open(f'{filepath}_metadata.json', 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            
            return True
            
        except Exception as e:
            print(f"保存模型错误: {e}")
            return False
    
    def load_model(self, filepath: str) -> bool:
        """加载模型"""
        try:
            with open(f'{filepath}.pkl', 'rb') as f:
                data = pickle.load(f)
            
            self.model = data['model']
            self.scaler = data['scaler']
            self.pca = data.get('pca')
            self.label_encoder = data['label_encoder']
            self.feature_names = data.get('feature_names', [])
            self.model_type = data.get('model_type', 'random_forest')
            self.class_names = data.get('class_names', ['好图片', '仪器故障', '噪音过大', '针尖问题', '其他问题'])
            self.training_history = data.get('training_history', {})
            self.model_params = data.get('model_params', {})
            self.use_pca = data.get('use_pca', True)
            self.pca_components = data.get('pca_components', 0.95)
            
            self.is_trained = True
            return True
            
        except Exception as e:
            print(f"加载模型错误: {e}")
            return False
    
    def get_training_summary(self) -> str:
        """获取训练摘要"""
        if not self.is_trained:
            return "模型未训练"
        
        summary = f"""
训练摘要 (scikit-learn版本)
--------------------
模型类型: {self.model_type}
分类类别: {len(self.class_names)}
特征维度: {len(self.feature_names)}
训练样本: {self.training_history.get('n_samples', 0)}
训练准确率: {self.training_history.get('accuracy', 0):.2%}
使用PCA: {'是' if self.use_pca else '否'}
        """
        return summary
    
    def get_feature_importance(self) -> Optional[np.ndarray]:
        """获取特征重要性"""
        if self.model is None:
            return None
        
        if hasattr(self.model, 'feature_importances_'):
            return self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            return np.abs(self.model.coef_).mean(axis=0)
        else:
            return None