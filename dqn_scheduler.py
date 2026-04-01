"""
DQN强化学习储能调度策略
调度储能电池的充放电以最小化用电成本
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import config


class DQNetwork(nn.Module):
    """深度Q网络"""
    
    def __init__(self, state_size: int, action_size: int, hidden_size: int = 128):
        super(DQNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_size)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class ReplayBuffer:
    """经验回放缓冲区"""
    
    def __init__(self, buffer_size: int):
        self.buffer = deque(maxlen=buffer_size)
        
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
        
    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones)
        )
        
    def __len__(self):
        return len(self.buffer)


class BatteryEnv:
    """
    储能电池调度环境
    状态: [SOC, hour, electricity_price, pv_output, load_demand]
    动作: 0=充电, 1=保持, 2=放电
    """
    
    def __init__(self, pv_data: np.ndarray, load_data: np.ndarray, 
                 price_data: np.ndarray):
        self.cfg = config.Config
        self.pv_data = pv_data
        self.load_data = load_data
        self.price_data = price_data
        
        self.state_size = 5
        self.action_size = 3
        
        self.reset()
        
    def reset(self):
        """重置环境"""
        self.current_step = 0
        self.soc = 0.5  # 初始SOC为50%
        self.total_cost = 0
        self.total_reward = 0
        return self._get_state()
    
    def _get_state(self) -> np.ndarray:
        """获取当前状态"""
        idx = self.current_step % len(self.pv_data)
        state = np.array([
            self.soc,
            self.pv_data[idx] / self.cfg.PV_INSTALL_CAPACITY,  # 归一化
            self.load_data[idx] / self.cfg.LOAD_PEAK,  # 归一化
            self.price_data[idx] / self.cfg.PRICE_PEAK,  # 归一化
            (idx % 24) / 24.0  # 小时归一化
        ], dtype=np.float32)
        return state
    
    def step(self, action: int) -> tuple:
        """
        执行动作
        返回: (next_state, reward, done, info)
        """
        idx = self.current_step % len(self.pv_data)
        hour = idx % 24
        
        pv = self.pv_data[idx]
        load = self.load_data[idx]
        price = self.price_data[idx]
        
        grid_power = load - pv  # 净负荷
        prev_soc = self.soc
        
        if action == 0:  # 充电
            charge_power = min(
                self.cfg.BATTERY_CHARGE_RATE,
                (self.cfg.BATTERY_MAX_SOC - self.soc) * self.cfg.BATTERY_CAPACITY
            )
            if charge_power > 0:
                self.soc += (charge_power * self.cfg.BATTERY_EFFICIENCY) / self.cfg.BATTERY_CAPACITY
            grid_power += charge_power  # 充电增加电网需求
            
        elif action == 2:  # 放电
            discharge_power = min(
                self.cfg.BATTERY_DISCHARGE_RATE,
                (self.soc - self.cfg.BATTERY_MIN_SOC) * self.cfg.BATTERY_CAPACITY
            )
            if discharge_power > 0:
                self.soc -= discharge_power / (self.cfg.BATTERY_EFFICIENCY * self.cfg.BATTERY_CAPACITY)
            grid_power -= discharge_power  # 放电减少电网需求
        
        self.soc = np.clip(self.soc, self.cfg.BATTERY_MIN_SOC, self.cfg.BATTERY_MAX_SOC)
        
        # 计算奖励
        step_cost = max(0, grid_power) * price  # 从电网购电成本
        
        # 惩罚极端SOC
        soc_penalty = 0
        if self.soc < self.cfg.BATTERY_MIN_SOC + 0.05:
            soc_penalty = -5
        elif self.soc > self.cfg.BATTERY_MAX_SOC - 0.05:
            soc_penalty = -5
        
        reward = -step_cost + soc_penalty
        self.total_cost += step_cost
        self.total_reward += reward
        
        self.current_step += 1
        done = self.current_step >= len(self.pv_data)
        
        info = {
            'grid_power': grid_power,
            'battery_power': grid_power - (load - pv),
            'soc': self.soc,
            'step_cost': step_cost,
            'total_cost': self.total_cost
        }
        
        return self._get_state(), reward, done, info


class DQNScheduler:
    """DQN调度器"""
    
    def __init__(self, pv_data: np.ndarray, load_data: np.ndarray, 
                 price_data: np.ndarray):
        self.cfg = config.Config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 创建环境
        self.env = BatteryEnv(pv_data, load_data, price_data)
        
        # 创建网络
        self.policy_net = DQNetwork(
            self.env.state_size, 
            self.env.action_size,
            self.cfg.DQN_HIDDEN_SIZE
        ).to(self.device)
        
        self.target_net = DQNetwork(
            self.env.state_size,
            self.env.action_size,
            self.cfg.DQN_HIDDEN_SIZE
        ).to(self.device)
        
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.cfg.DQN_LR)
        self.memory = ReplayBuffer(self.cfg.DQN_BUFFER_SIZE)
        
        self.is_trained = False
        self.training_history = []
        
    def select_action(self, state: np.ndarray, epsilon: float = 0.1) -> int:
        """选择动作 (epsilon-greedy)"""
        if random.random() < epsilon:
            return random.randint(0, self.env.action_size - 1)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            return q_values.argmax(1).item()
    
    def train(self, episodes: int = None, verbose: bool = True) -> dict:
        """训练DQN"""
        episodes = episodes or self.cfg.DQN_TRAINING_EPISODES
        
        if verbose:
            print(f"开始DQN训练 (共{episodes}轮)...")
        
        for episode in range(episodes):
            state = self.env.reset()
            episode_reward = 0
            epsilon = max(0.01, 1.0 - episode / (episodes * 0.8))
            
            done = False
            while not done:
                action = self.select_action(state, epsilon)
                next_state, reward, done, info = self.env.step(action)
                
                self.memory.push(state, action, reward, next_state, done)
                episode_reward += reward
                
                # 训练
                if len(self.memory) >= self.cfg.DQN_BATCH_SIZE:
                    self._optimize()
                
                state = next_state
            
            self.training_history.append({
                'episode': episode,
                'reward': episode_reward,
                'total_cost': self.env.total_cost,
                'epsilon': epsilon
            })
            
            if verbose and (episode + 1) % 20 == 0:
                print(f"  Episode [{episode+1}/{episodes}], "
                      f"Reward: {episode_reward:.2f}, "
                      f"Cost: {self.env.total_cost:.2f}, "
                      f"ε: {epsilon:.3f}")
            
            # 更新目标网络
            if (episode + 1) % 10 == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())
        
        self.is_trained = True
        
        # 获取最终策略
        return self._get_optimal_schedule(verbose)
    
    def _optimize(self):
        """优化网络"""
        states, actions, rewards, next_states, dones = self.memory.sample(self.cfg.DQN_BATCH_SIZE)
        
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # 计算当前Q值
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # 计算目标Q值
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + self.cfg.DQN_GAMMA * next_q * (1 - dones)
        
        # 计算损失并优化
        loss = nn.MSELoss()(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
    
    def _get_optimal_schedule(self, verbose: bool = False) -> dict:
        """获取最优调度方案"""
        state = self.env.reset()
        schedule = {
            'actions': [],
            'soc_history': [],
            'battery_power': [],
            'grid_power': [],
            'costs': [],
            'total_cost': 0
        }
        
        done = False
        while not done:
            action = self.select_action(state, epsilon=0)  # 贪心策略
            next_state, reward, done, info = self.env.step(action)
            
            schedule['actions'].append(action)
            schedule['soc_history'].append(info['soc'])
            schedule['battery_power'].append(info['battery_power'])
            schedule['grid_power'].append(info['grid_power'])
            schedule['costs'].append(info['step_cost'])
            schedule['total_cost'] = info['total_cost']
            
            state = next_state
        
        if verbose:
            print(f"\n最优调度结果:")
            print(f"  总成本: {schedule['total_cost']:.2f} 元")
            print(f"  最终SOC: {schedule['soc_history'][-1]:.2%}")
            
        return schedule
    
    def get_rule_based_schedule(self) -> dict:
        """规则策略: 谷充峰放"""
        cfg = self.cfg
        schedule = {
            'actions': [],
            'soc_history': [],
            'battery_power': [],
            'grid_power': [],
            'costs': [],
            'total_cost': 0
        }
        
        state = self.env.reset()
        done = False
        
        while not done:
            idx = self.env.current_step % len(self.env.pv_data)
            price = self.env.price_data[idx]
            
            # 规则: 谷电价充电, 峰电价放电
            if price < cfg.PRICE_NORMAL * 0.7 and self.env.soc < cfg.BATTERY_MAX_SOC:
                action = 0  # 谷电价充电
            elif price > cfg.PRICE_NORMAL * 1.3 and self.env.soc > cfg.BATTERY_MIN_SOC:
                action = 2  # 峰电价放电
            else:
                action = 1  # 保持
            
            next_state, reward, done, info = self.env.step(action)
            
            schedule['actions'].append(action)
            schedule['soc_history'].append(info['soc'])
            schedule['battery_power'].append(info['battery_power'])
            schedule['grid_power'].append(info['grid_power'])
            schedule['costs'].append(info['step_cost'])
            schedule['total_cost'] = info['total_cost']
            
            state = next_state
        
        return schedule


if __name__ == "__main__":
    # 测试DQN调度
    from data_generator import DataGenerator
    
    print("生成测试数据...")
    gen = DataGenerator(num_days=7)
    df = gen.generate_all_data()
    
    pv_data = df['pv_output'].values
    load_data = df['load_demand'].values
    price_data = df['electricity_price'].values
    
    print("训练DQN调度器...")
    scheduler = DQNScheduler(pv_data, load_data, price_data)
    result = scheduler.train(episodes=50)
    
    # 对比规则策略
    print("\n对比规则策略...")
    rule_result = scheduler.get_rule_based_schedule()
    print(f"  规则策略总成本: {rule_result['total_cost']:.2f} 元")
    print(f"  DNN策略总成本: {result['total_cost']:.2f} 元")