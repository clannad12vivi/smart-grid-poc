"""
数据生成器 - 模拟光伏出力、负荷需求、电价数据
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import config


class DataGenerator:
    """数据生成器类"""
    
    def __init__(self, num_days: int = None):
        self.num_days = num_days or config.Config.NUM_DAYS
        self.steps_per_day = config.Config.STEPS_PER_DAY
        self.total_steps = self.num_days * self.steps_per_day
        
    def generate_time_index(self) -> pd.DatetimeIndex:
        """生成时间索引"""
        start_time = datetime(2024, 1, 1, 0, 0)
        timestamps = [start_time + timedelta(hours=i) for i in range(self.total_steps)]
        return pd.DatetimeIndex(timestamps)
    
    def generate_pv_output(self) -> np.ndarray:
        """
        生成光伏出力数据
        模拟白天有光照，晚上无出力
        """
        pv_data = np.zeros(self.total_steps)
        
        for day in range(self.num_days):
            for hour in range(self.steps_per_day):
                idx = day * self.steps_per_day + hour
                
                # 光伏出力曲线 (正弦波 + 噪声)
                if 6 <= hour <= 18:  # 白天6-18点
                    # 模拟云量变化 (0.6-1.0)
                    cloud_factor = 0.6 + 0.4 * np.random.random()
                    
                    # 正弦曲线模拟日出日落
                    solar_hour = (hour - 6) / 12 * np.pi
                    solar_curve = np.sin(solar_hour)
                    
                    # 基础出力
                    base_output = config.Config.PV_INSTALL_CAPACITY * solar_curve * cloud_factor
                    
                    # 添加随机波动
                    noise = np.random.normal(0, 5)
                    pv_data[idx] = max(0, base_output + noise)
                else:
                    pv_data[idx] = 0  # 夜间无出力
        
        return pv_data
    
    def generate_load_demand(self) -> np.ndarray:
        """
        生成负荷需求数据
        模拟日间高峰、夜间低谷的用电模式
        """
        load_data = np.zeros(self.total_steps)
        
        for day in range(self.num_days):
            for hour in range(self.steps_per_day):
                idx = day * self.steps_per_day + hour
                
                # 基础负荷
                base = config.Config.LOAD_BASE
                
                # 时段系数
                if 7 <= hour <= 9:  # 早高峰
                    time_factor = 1.3
                elif 11 <= hour <= 13:  # 午间
                    time_factor = 1.1
                elif 18 <= hour <= 21:  # 晚高峰
                    time_factor = 1.4
                elif 0 <= hour <= 5:  # 夜间低谷
                    time_factor = 0.5
                else:
                    time_factor = 1.0
                
                # 周末系数 (周末负荷更低)
                is_weekend = (day % 7) >= 5
                weekend_factor = 0.85 if is_weekend else 1.0
                
                # 温度影响 (模拟夏冬季节)
                seasonal_factor = 1.0 + 0.2 * np.sin(2 * np.pi * day / 365)
                
                # 计算负荷
                load = base * time_factor * weekend_factor * seasonal_factor
                
                # 添加随机波动
                noise = np.random.normal(0, 8)
                load_data[idx] = max(10, load + noise)
        
        return load_data
    
    def generate_electricity_price(self) -> np.ndarray:
        """
        生成电价数据
        峰谷平三种电价
        """
        price_data = np.zeros(self.total_steps)
        
        for day in range(self.num_days):
            for hour in range(self.steps_per_day):
                idx = day * self.steps_per_day + hour
                
                # 时段定价
                if 7 <= hour <= 9 or 17 <= hour <= 21:  # 峰时
                    price = config.Config.PRICE_PEAK
                elif 23 <= hour <= 5:  # 谷时
                    price = config.Config.PRICE_VALLEY
                else:  # 平时
                    price = config.Config.PRICE_NORMAL
                
                # 添加小幅随机波动 (±10%)
                noise_factor = 1 + np.random.uniform(-0.1, 0.1)
                price_data[idx] = price * noise_factor
        
        return price_data
    
    def generate_all_data(self) -> pd.DataFrame:
        """生成所有模拟数据"""
        df = pd.DataFrame()
        df['timestamp'] = self.generate_time_index()
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['pv_output'] = self.generate_pv_output()
        df['load_demand'] = self.generate_load_demand()
        df['electricity_price'] = self.generate_electricity_price()
        
        # 计算净负荷 (负荷 - 光伏)
        df['net_load'] = df['load_demand'] - df['pv_output']
        
        # 定义电价时段类型
        def get_price_period(hour):
            if 7 <= hour <= 9 or 17 <= hour <= 21:
                return 'peak'
            elif 23 <= hour <= 5:
                return 'valley'
            else:
                return 'normal'
        
        df['price_period'] = df['hour'].apply(get_price_period)
        
        return df
    
    def generate_training_data(self, lookback: int = 24) -> tuple:
        """
        生成LSTM训练数据
        返回: (X, y) 特征和标签
        """
        df = self.generate_all_data()
        
        # 特征: [hour, day_of_week, pv(t-1), pv(t-2), load(t-1), load(t-2)]
        # 这里简化为使用历史24小时数据
        
        X_pv, y_pv = [], []
        X_load, y_load = [], []
        
        for i in range(lookback, len(df)):
            # PV预测特征
            pv_features = df['pv_output'].iloc[i-lookback:i].values
            pv_target = df['pv_output'].iloc[i]
            X_pv.append(pv_features)
            y_pv.append(pv_target)
            
            # Load预测特征
            load_features = df['load_demand'].iloc[i-lookback:i].values
            load_target = df['load_demand'].iloc[i]
            X_load.append(load_features)
            y_load.append(load_target)
        
        return (
            (np.array(X_pv), np.array(y_pv)),
            (np.array(X_load), np.array(y_load)),
            df
        )


def generate_demo_data() -> pd.DataFrame:
    """生成演示用数据"""
    generator = DataGenerator(num_days=7)  # 生成7天数据用于演示
    return generator.generate_all_data()


if __name__ == "__main__":
    # 测试数据生成
    gen = DataGenerator(num_days=7)
    df = gen.generate_all_data()
    print(df.head(24))
    print(f"\n数据形状: {df.shape}")
    print(f"\n统计信息:\n{df.describe()}")