"""
LSTM预测模型 - 光伏出力与负荷需求预测
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, Optional
import config


class LSTMModel(nn.Module):
    """LSTM预测模型"""
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, output_size: int):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )
        
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        lstm_out, _ = self.lstm(x)
        # 取最后一个时间步的输出
        out = self.fc(lstm_out[:, -1, :])
        return out


class LSTMPredictor:
    """LSTM预测器封装类"""
    
    def __init__(self, input_size: int = 24, hidden_size: int = None, 
                 num_layers: int = None, output_size: int = 1):
        self.input_size = input_size
        self.hidden_size = hidden_size or config.Config.LSTM_HIDDEN_SIZE
        self.num_layers = num_layers or config.Config.LSTM_NUM_LAYERS
        self.output_size = output_size
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 初始化模型
        self.pv_model = LSTMModel(1, self.hidden_size, self.num_layers, output_size).to(self.device)
        self.load_model = LSTMModel(1, self.hidden_size, self.num_layers, output_size).to(self.device)
        
        # 归一化器
        self.pv_scaler = MinMaxScaler()
        self.load_scaler = MinMaxScaler()
        
        self.is_trained = False
        
    def prepare_sequence(self, data: np.ndarray, scaler: MinMaxScaler, 
                         fit: bool = False) -> np.ndarray:
        """准备序列数据"""
        if fit:
            scaled = scaler.fit_transform(data.reshape(-1, 1))
        else:
            scaled = scaler.transform(data.reshape(-1, 1))
        return scaled
    
    def create_sequences(self, data: np.ndarray, seq_length: int = 24) -> Tuple[np.ndarray, np.ndarray]:
        """创建训练序列"""
        X, y = [], []
        for i in range(len(data) - seq_length):
            X.append(data[i:i+seq_length])
            y.append(data[i+seq_length])
        return np.array(X), np.array(y)
    
    def train(self, pv_data: np.ndarray, load_data: np.ndarray, 
              epochs: int = None, batch_size: int = None,
              verbose: bool = True) -> dict:
        """训练模型"""
        epochs = epochs or config.Config.LSTM_EPOCHS
        batch_size = batch_size or config.Config.LSTM_BATCH_SIZE
        
        # 准备数据
        pv_scaled = self.prepare_sequence(pv_data, self.pv_scaler, fit=True).flatten()
        load_scaled = self.prepare_sequence(load_data, self.load_scaler, fit=True).flatten()
        
        # 创建序列
        X_pv, y_pv = self.create_sequences(pv_scaled, self.input_size)
        X_load, y_load = self.create_sequences(load_scaled, self.input_size)
        
        # 转换为tensor
        X_pv = torch.FloatTensor(X_pv).unsqueeze(-1).to(self.device)
        y_pv = torch.FloatTensor(y_pv).to(self.device)
        X_load = torch.FloatTensor(X_load).unsqueeze(-1).to(self.device)
        y_load = torch.FloatTensor(y_load).to(self.device)
        
        # 创建DataLoader
        pv_dataset = TensorDataset(X_pv, y_pv)
        load_dataset = TensorDataset(X_load, y_load)
        
        pv_loader = DataLoader(pv_dataset, batch_size=batch_size, shuffle=True)
        load_loader = DataLoader(load_dataset, batch_size=batch_size, shuffle=True)
        
        # 优化器
        pv_optimizer = torch.optim.Adam(self.pv_model.parameters(), lr=0.001)
        load_optimizer = torch.optim.Adam(self.load_model.parameters(), lr=0.001)
        
        # 损失函数
        criterion = nn.MSELoss()
        
        # 训练PV模型
        self.pv_model.train()
        pv_losses = []
        
        if verbose:
            print("训练光伏预测模型...")
            
        for epoch in range(epochs):
            epoch_loss = 0
            for batch_X, batch_y in pv_loader:
                pv_optimizer.zero_grad()
                outputs = self.pv_model(batch_X)
                loss = criterion(outputs.squeeze(), batch_y)
                loss.backward()
                pv_optimizer.step()
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(pv_loader)
            pv_losses.append(avg_loss)
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"  PV Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.6f}")
        
        # 训练Load模型
        self.load_model.train()
        load_losses = []
        
        if verbose:
            print("\n训练负荷预测模型...")
            
        for epoch in range(epochs):
            epoch_loss = 0
            for batch_X, batch_y in load_loader:
                load_optimizer.zero_grad()
                outputs = self.load_model(batch_X)
                loss = criterion(outputs.squeeze(), batch_y)
                loss.backward()
                load_optimizer.step()
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(load_loader)
            load_losses.append(avg_loss)
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"  Load Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.6f}")
        
        self.is_trained = True
        
        return {
            'pv_losses': pv_losses,
            'load_losses': load_losses,
            'final_pv_loss': pv_losses[-1],
            'final_load_loss': load_losses[-1]
        }
    
    def predict(self, historical_pv: np.ndarray, historical_load: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        预测未来24小时的光伏和负荷
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用train()方法")
        
        self.pv_model.eval()
        self.load_model.eval()
        
        # 准备输入数据
        pv_scaled = self.prepare_sequence(historical_pv, self.pv_scaler).flatten()
        load_scaled = self.prepare_sequence(historical_load, self.load_scaler).flatten()
        
        # 取最后input_size个数据点
        pv_input = pv_scaled[-self.input_size:]
        load_input = load_scaled[-self.input_size:]
        
        # 预测未来24小时
        pv_predictions = []
        load_predictions = []
        
        current_pv = pv_input.copy()
        current_load = load_input.copy()
        
        with torch.no_grad():
            for _ in range(24):
                # PV预测
                pv_tensor = torch.FloatTensor(current_pv).unsqueeze(0).unsqueeze(-1).to(self.device)
                pv_pred = self.pv_model(pv_tensor).cpu().numpy()[0, 0]
                pv_predictions.append(pv_pred)
                current_pv = np.roll(current_pv, -1)
                current_pv[-1] = pv_pred
                
                # Load预测
                load_tensor = torch.FloatTensor(current_load).unsqueeze(0).unsqueeze(-1).to(self.device)
                load_pred = self.load_model(load_tensor).cpu().numpy()[0, 0]
                load_predictions.append(load_pred)
                current_load = np.roll(current_load, -1)
                current_load[-1] = load_pred
        
        # 反归一化
        pv_predictions = self.pv_scaler.inverse_transform(
            np.array(pv_predictions).reshape(-1, 1)
        ).flatten()
        load_predictions = self.load_scaler.inverse_transform(
            np.array(load_predictions).reshape(-1, 1)
        ).flatten()
        
        # 确保非负
        pv_predictions = np.maximum(0, pv_predictions)
        load_predictions = np.maximum(0, load_predictions)
        
        return pv_predictions, load_predictions
    
    def predict_next_hour(self, last_24_pv: np.ndarray, last_24_load: np.ndarray) -> Tuple[float, float]:
        """预测下一小时的光伏和负荷"""
        pv_pred, load_pred = self.predict(last_24_pv, last_24_load)
        return pv_pred[0], load_pred[0]
    
    def save_model(self, path: str):
        """保存模型"""
        torch.save({
            'pv_model': self.pv_model.state_dict(),
            'load_model': self.load_model.state_dict(),
            'pv_scaler': self.pv_scaler,
            'load_scaler': self.load_scaler
        }, path)
        
    def load_model(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.pv_model.load_state_dict(checkpoint['pv_model'])
        self.load_model.load_state_dict(checkpoint['load_model'])
        self.pv_scaler = checkpoint['pv_scaler']
        self.load_scaler = checkpoint['load_scaler']
        self.is_trained = True


def train_and_predict(pv_data: np.ndarray, load_data: np.ndarray, 
                      lookback: int = 24) -> Tuple[np.ndarray, np.ndarray, LSTMPredictor]:
    """
    训练LSTM模型并进行预测的便捷函数
    """
    predictor = LSTMPredictor(input_size=lookback)
    
    # 训练
    history = predictor.train(pv_data, load_data, verbose=True)
    
    # 预测未来24小时
    last_24_pv = pv_data[-lookback:]
    last_24_load = load_data[-lookback:]
    
    pv_pred, load_pred = predictor.predict(last_24_pv, last_24_load)
    
    return pv_pred, load_pred, predictor, history


if __name__ == "__main__":
    # 测试
    from data_generator import DataGenerator
    
    print("生成训练数据...")
    gen = DataGenerator(num_days=30)
    df = gen.generate_all_data()
    
    pv_data = df['pv_output'].values
    load_data = df['load_demand'].values
    
    print("训练LSTM模型...")
    pv_pred, load_pred, predictor, history = train_and_predict(pv_data, load_data)
    
    print(f"\n预测结果 (未来24小时):")
    print(f"PV预测: min={pv_pred.min():.2f}, max={pv_pred.max():.2f}, mean={pv_pred.mean():.2f}")
    print(f"Load预测: min={load_pred.min():.2f}, max={load_pred.max():.2f}, mean={load_pred.mean():.2f}")