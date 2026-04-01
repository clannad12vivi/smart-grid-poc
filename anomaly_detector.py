"""
自编码器异常检测 - 检测电网运行异常
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from typing import Tuple, List, Optional
import config


class Autoencoder(nn.Module):
    """自编码器模型"""
    
    def __init__(self, input_size: int, hidden_size: int, latent_size: int):
        super(Autoencoder, self).__init__()
        
        # 编码器
        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, latent_size),
            nn.ReLU()
        )
        
        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, input_size)
        )
        
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
    
    def encode(self, x):
        return self.encoder(x)


class AnomalyDetector:
    """异常检测器"""
    
    def __init__(self, input_size: int = 24, hidden_size: int = None, 
                 latent_size: int = None):
        self.input_size = input_size
        self.hidden_size = hidden_size or config.Config.AE_HIDDEN_SIZE
        self.latent_size = latent_size or config.Config.AE_LATENT_SIZE
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.model = Autoencoder(
            self.input_size, 
            self.hidden_size, 
            self.latent_size
        ).to(self.device)
        
        self.scaler = StandardScaler()
        self.threshold = None
        self.is_trained = False
        
    def create_features(self, pv_data: np.ndarray, load_data: np.ndarray,
                       price_data: np.ndarray) -> np.ndarray:
        """
        创建特征向量
        将24小时的数据组合成一个特征向量
        """
        num_samples = len(pv_data) // 24
        features = []
        
        for i in range(num_samples):
            start_idx = i * 24
            end_idx = start_idx + 24
            
            if end_idx > len(pv_data):
                break
                
            # 组合特征: [pv_1...pv_24, load_1...load_24, price_1...price_24]
            # 简化为每小时的净负荷
            feature = load_data[start_idx:end_idx] - pv_data[start_idx:end_idx]
            features.append(feature)
        
        return np.array(features)
    
    def train(self, pv_data: np.ndarray, load_data: np.ndarray, 
              price_data: np.ndarray, epochs: int = 100, 
              batch_size: int = 32, verbose: bool = True) -> dict:
        """训练自编码器"""
        
        # 创建特征
        features = self.create_features(pv_data, load_data, price_data)
        
        if len(features) == 0:
            raise ValueError("数据不足以创建特征向量")
        
        # 归一化
        features_scaled = self.scaler.fit_transform(features)
        
        # 转换为tensor
        dataset = TensorDataset(torch.FloatTensor(features_scaled))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # 优化器
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        
        # 训练
        self.model.train()
        losses = []
        
        if verbose:
            print("训练自编码器...")
            
        for epoch in range(epochs):
            epoch_loss = 0
            for batch in loader:
                batch_x = batch[0].to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_x)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(loader)
            losses.append(avg_loss)
            
            if verbose and (epoch + 1) % 20 == 0:
                print(f"  Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.6f}")
        
        # 计算重构误差阈值
        self.model.eval()
        with torch.no_grad():
            features_tensor = torch.FloatTensor(features_scaled).to(self.device)
            reconstructed = self.model(features_tensor).cpu().numpy()
            
        reconstruction_errors = np.mean((features_scaled - reconstructed) ** 2, axis=1)
        self.threshold = np.percentile(reconstruction_errors, 95)  # 95百分位
        
        self.is_trained = True
        
        if verbose:
            print(f"\n异常检测阈值: {self.threshold:.6f}")
            print(f"训练集重构误差范围: [{reconstruction_errors.min():.6f}, {reconstruction_errors.max():.6f}]")
        
        return {
            'losses': losses,
            'threshold': self.threshold,
            'reconstruction_errors': reconstruction_errors
        }
    
    def detect(self, pv_data: np.ndarray, load_data: np.ndarray,
               price_data: np.ndarray) -> List[dict]:
        """检测异常"""
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用train()方法")
        
        features = self.create_features(pv_data, load_data, price_data)
        features_scaled = self.scaler.transform(features)
        
        self.model.eval()
        with torch.no_grad():
            features_tensor = torch.FloatTensor(features_scaled).to(self.device)
            reconstructed = self.model(features_tensor).cpu().numpy()
        
        reconstruction_errors = np.mean((features_scaled - reconstructed) ** 2, axis=1)
        
        results = []
        for i, error in enumerate(reconstruction_errors):
            is_anomaly = error > self.threshold
            results.append({
                'day': i,
                'reconstruction_error': error,
                'threshold': self.threshold,
                'is_anomaly': is_anomaly,
                'anomaly_score': error / self.threshold
            })
        
        return results
    
    def detect_realtime(self, pv_window: np.ndarray, load_window: np.ndarray) -> dict:
        """实时异常检测 (单次检测)"""
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        # 计算净负荷
        feature = load_window - pv_window
        feature = feature.reshape(1, -1)
        
        # 归一化
        feature_scaled = self.scaler.transform(feature)
        
        # 重构
        self.model.eval()
        with torch.no_grad():
            feature_tensor = torch.FloatTensor(feature_scaled).to(self.device)
            reconstructed = self.model(feature_tensor).cpu().numpy()
        
        # 计算重构误差
        error = np.mean((feature_scaled - reconstructed) ** 2)
        is_anomaly = error > self.threshold
        
        return {
            'reconstruction_error': error,
            'threshold': self.threshold,
            'is_anomaly': is_anomaly,
            'anomaly_score': error / self.threshold if self.threshold > 0 else 0
        }
    
    def inject_anomalies(self, pv_data: np.ndarray, load_data: np.ndarray,
                        anomaly_type: str = 'spike', 
                        anomaly_indices: List[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """注入异常用于测试"""
        pv_anomaly = pv_data.copy()
        load_anomaly = load_data.copy()
        
        if anomaly_indices is None:
            # 随机选择异常位置
            num_anomalies = max(1, len(pv_data) // 100)
            anomaly_indices = np.random.choice(len(pv_data), num_anomalies, replace=False)
        
        for idx in anomaly_indices:
            if anomaly_type == 'spike':
                # 负荷突增
                load_anomaly[idx] *= 2.0
            elif anomaly_type == 'drop':
                # 光伏骤降
                pv_anomaly[idx] *= 0.1
            elif anomaly_type == 'noise':
                # 添加噪声
                load_anomaly[idx] += np.random.normal(0, 30)
        
        return pv_anomaly, load_anomaly, anomaly_indices


def train_and_test_anomaly_detector(pv_data: np.ndarray, load_data: np.ndarray,
                                   price_data: np.ndarray) -> Tuple[AnomalyDetector, dict]:
    """训练并测试异常检测器"""
    detector = AnomalyDetector()
    
    # 训练
    train_result = detector.train(pv_data, load_data, price_data, verbose=True)
    
    # 正常数据检测
    normal_results = detector.detect(pv_data, load_data, price_data)
    
    # 注入异常
    pv_anomaly, load_anomaly, anomaly_indices = detector.inject_anomalies(
        pv_data, load_data, anomaly_type='spike'
    )
    
    # 异常数据检测
    anomaly_results = detector.detect(pv_anomaly, load_anomaly, price_data)
    
    # 统计
    normal_anomalies = sum(1 for r in normal_results if r['is_anomaly'])
    detected_anomalies = sum(1 for r in anomaly_results if r['is_anomaly'])
    
    test_result = {
        'normal_data_anomalies': normal_anomalies,
        'anomaly_data_anomalies': detected_anomalies,
        'injected_anomaly_indices': anomaly_indices,
        'detection_rate': detected_anomalies / len(anomaly_results) if anomaly_results else 0
    }
    
    return detector, {'train': train_result, 'test': test_result}


if __name__ == "__main__":
    # 测试异常检测
    from data_generator import DataGenerator
    
    print("生成测试数据...")
    gen = DataGenerator(num_days=30)
    df = gen.generate_all_data()
    
    pv_data = df['pv_output'].values
    load_data = df['load_demand'].values
    price_data = df['electricity_price'].values
    
    print("\n训练并测试异常检测器...")
    detector, results = train_and_test_anomaly_detector(pv_data, load_data, price_data)
    
    print(f"\n测试结果:")
    print(f"  正常数据异常数: {results['test']['normal_data_anomalies']}")
    print(f"  异常数据检测数: {results['test']['anomaly_data_anomalies']}")
    print(f"  检测率: {results['test']['detection_rate']:.2%}")