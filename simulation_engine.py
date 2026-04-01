"""
仿真引擎 - 整合所有模块进行电网调度仿真
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import config


class SimulationEngine:
    """电网调度仿真引擎"""
    
    def __init__(self):
        self.cfg = config.Config
        self.reset()
        
    def reset(self):
        """重置仿真状态"""
        self.soc = 0.5  # 初始SOC
        self.current_step = 0
        self.history = {
            'timestamp': [],
            'pv_output': [],
            'load_demand': [],
            'net_load': [],
            'battery_power': [],
            'grid_power': [],
            'soc': [],
            'electricity_price': [],
            'cost': [],
            'cumulative_cost': [],
            'action': [],
            'anomaly_score': []
        }
        self.total_cost = 0
        
    def step(self, pv: float, load: float, price: float,
             action: int = None, anomaly_score: float = 0) -> dict:
        """
        执行一步仿真
        
        参数:
            pv: 光伏出力 (kW)
            load: 负荷需求 (kW)
            price: 电价 (元/kWh)
            action: 电池动作 (0=充电, 1=保持, 2=放电)
            anomaly_score: 异常分数
        
        返回:
            step_info: 当前步信息字典
        """
        # 计算净负荷
        net_load = load - pv
        battery_power = 0
        
        # 自动决策 (如果未指定动作)
        if action is None:
            action = self._auto_decision(net_load, price)
        
        # 执行动作
        if action == 0:  # 充电
            charge_power = min(
                self.cfg.BATTERY_CHARGE_RATE,
                (self.cfg.BATTERY_MAX_SOC - self.soc) * self.cfg.BATTERY_CAPACITY
            )
            if charge_power > 0:
                self.soc += (charge_power * self.cfg.BATTERY_EFFICIENCY) / self.cfg.BATTERY_CAPACITY
                battery_power = -charge_power  # 负值表示充电
            grid_power = net_load + charge_power
            
        elif action == 2:  # 放电
            discharge_power = min(
                self.cfg.BATTERY_DISCHARGE_RATE,
                (self.soc - self.cfg.BATTERY_MIN_SOC) * self.cfg.BATTERY_CAPACITY
            )
            if discharge_power > 0:
                self.soc -= discharge_power / (self.cfg.BATTERY_EFFICIENCY * self.cfg.BATTERY_CAPACITY)
                battery_power = discharge_power  # 正值表示放电
            grid_power = net_load - discharge_power
            
        else:  # 保持
            grid_power = net_load
        
        # 限制SOC范围
        self.soc = np.clip(self.soc, self.cfg.BATTERY_MIN_SOC, self.cfg.BATTERY_MAX_SOC)
        
        # 计算成本
        step_cost = max(0, grid_power) * price
        self.total_cost += step_cost
        
        # 记录历史
        self.current_step += 1
        self.history['timestamp'].append(self.current_step)
        self.history['pv_output'].append(pv)
        self.history['load_demand'].append(load)
        self.history['net_load'].append(net_load)
        self.history['battery_power'].append(battery_power)
        self.history['grid_power'].append(grid_power)
        self.history['soc'].append(self.soc)
        self.history['electricity_price'].append(price)
        self.history['cost'].append(step_cost)
        self.history['cumulative_cost'].append(self.total_cost)
        self.history['action'].append(action)
        self.history['anomaly_score'].append(anomaly_score)
        
        return {
            'step': self.current_step,
            'pv': pv,
            'load': load,
            'net_load': net_load,
            'battery_power': battery_power,
            'grid_power': grid_power,
            'soc': self.soc,
            'price': price,
            'cost': step_cost,
            'total_cost': self.total_cost,
            'action': action
        }
    
    def _auto_decision(self, net_load: float, price: float) -> int:
        """自动决策策略"""
        # 简单规则: 谷充峰放
        if price < self.cfg.PRICE_NORMAL * 0.7 and self.soc < self.cfg.BATTERY_MAX_SOC:
            return 0  # 充电
        elif price > self.cfg.PRICE_NORMAL * 1.3 and self.soc > self.cfg.BATTERY_MIN_SOC:
            return 2  # 放电
        else:
            return 1  # 保持
    
    def run_simulation(self, pv_data: np.ndarray, load_data: np.ndarray,
                      price_data: np.ndarray, actions: List[int] = None,
                      anomaly_scores: List[float] = None) -> pd.DataFrame:
        """
        运行完整仿真
        
        参数:
            pv_data: 光伏出力序列
            load_data: 负荷需求序列
            price_data: 电价序列
            actions: 预定义动作序列 (可选)
            anomaly_scores: 异常分数序列 (可选)
        
        返回:
            结果DataFrame
        """
        self.reset()
        
        num_steps = len(pv_data)
        
        for i in range(num_steps):
            action = actions[i] if actions and i < len(actions) else None
            anomaly = anomaly_scores[i] if anomaly_scores and i < len(anomaly_scores) else 0
            
            self.step(
                pv=pv_data[i],
                load=load_data[i],
                price=price_data[i],
                action=action,
                anomaly_score=anomaly
            )
        
        return self.get_history_df()
    
    def get_history_df(self) -> pd.DataFrame:
        """获取历史记录DataFrame"""
        return pd.DataFrame(self.history)
    
    def get_statistics(self) -> dict:
        """获取统计信息"""
        if not self.history['timestamp']:
            return {}
        
        df = self.get_history_df()
        
        return {
            'total_steps': len(df),
            'total_cost': df['cost'].sum(),
            'avg_cost_per_hour': df['cost'].mean(),
            'avg_pv': df['pv_output'].mean(),
            'avg_load': df['load_demand'].mean(),
            'avg_net_load': df['net_load'].mean(),
            'avg_soc': df['soc'].mean(),
            'pv_utilization': df['pv_output'].sum() / (self.cfg.PV_INSTALL_CAPACITY * len(df)),
            'battery_discharge_hours': (df['battery_power'] > 0).sum(),
            'battery_charge_hours': (df['battery_power'] < 0).sum(),
            'peak_shaving': max(0, df['load_demand'].max() - df['grid_power'].max()),
            'anomaly_hours': (df['anomaly_score'] > 1.0).sum() if 'anomaly_score' in df.columns else 0
        }
    
    def compare_strategies(self, pv_data: np.ndarray, load_data: np.ndarray,
                          price_data: np.ndarray, 
                          dqn_actions: List[int] = None) -> pd.DataFrame:
        """比较不同策略"""
        results = []
        
        # 策略1: 无储能
        self.reset()
        for i in range(len(pv_data)):
            self.step(pv_data[i], load_data[i], price_data[i], action=1)  # 保持
        no_battery_cost = self.total_cost
        results.append({'strategy': '无储能', 'total_cost': no_battery_cost})
        
        # 策略2: 规则策略
        self.reset()
        for i in range(len(pv_data)):
            self.step(pv_data[i], load_data[i], price_data[i])  # 自动决策
        rule_cost = self.total_cost
        results.append({'strategy': '规则策略', 'total_cost': rule_cost})
        
        # 策略3: DQN策略 (如果提供)
        if dqn_actions:
            self.reset()
            for i in range(len(pv_data)):
                action = dqn_actions[i] if i < len(dqn_actions) else 1
                self.step(pv_data[i], load_data[i], price_data[i], action=action)
            dqn_cost = self.total_cost
            results.append({'strategy': 'DQN策略', 'total_cost': dqn_cost})
        
        return pd.DataFrame(results)


class PowerFlowCalculator:
    """潮流计算 (简化版)"""
    
    def __init__(self):
        self.base_voltage = 380  # V
        self.base_frequency = 50  # Hz
        
    def calculate_simple_flow(self, pv: float, load: float, 
                              battery: float) -> dict:
        """简化的潮流计算"""
        grid_power = load - pv - battery
        
        # 简单的电压降估算
        voltage_drop = abs(grid_power) * 0.001  # 简化估算
        voltage = self.base_voltage * (1 - voltage_drop)
        
        # 频率偏差 (简化)
        frequency_deviation = grid_power * 0.0001
        frequency = self.base_frequency + frequency_deviation
        
        return {
            'grid_power': grid_power,
            'voltage': voltage,
            'frequency': frequency,
            'voltage_deviation': abs(voltage - self.base_voltage) / self.base_voltage * 100,
            'frequency_deviation': abs(frequency - self.base_frequency)
        }


if __name__ == "__main__":
    # 测试仿真引擎
    from data_generator import DataGenerator
    
    print("生成测试数据...")
    gen = DataGenerator(num_days=7)
    df = gen.generate_all_data()
    
    pv_data = df['pv_output'].values
    load_data = df['load_demand'].values
    price_data = df['electricity_price'].values
    
    print("\n运行仿真...")
    engine = SimulationEngine()
    result_df = engine.run_simulation(pv_data, load_data, price_data)
    
    print("\n统计信息:")
    stats = engine.get_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value:.2f}" if isinstance(value, float) else f"  {key}: {value}")
    
    print("\n比较不同策略...")
    comparison = engine.compare_strategies(pv_data, load_data, price_data)
    print(comparison)