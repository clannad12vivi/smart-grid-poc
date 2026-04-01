"""
配置文件 - AI智慧电网调度模拟系统
"""

# ============== 模拟参数 ==============
class Config:
    """系统配置类"""
    
    # 时间设置
    NUM_DAYS = 30  # 模拟天数
    STEPS_PER_DAY = 24  # 每天24个时间点
    
    # 光伏参数 (kW)
    PV_INSTALL_CAPACITY = 100  # 安装容量
    PV_PEAK_HOURS = [10, 11, 12, 13, 14, 15]  # 峰值时段
    
    # 负荷参数 (kW)
    LOAD_BASE = 50  # 基础负荷
    LOAD_PEAK = 120  # 峰值负荷
    
    # 储能参数
    BATTERY_CAPACITY = 200  # 电池容量 (kWh)
    BATTERY_MAX_SOC = 0.95  # 最大荷电状态
    BATTERY_MIN_SOC = 0.20  # 最小荷电状态
    BATTERY_CHARGE_RATE = 40  # 充电功率 (kW)
    BATTERY_DISCHARGE_RATE = 40  # 放电功率 (kW)
    BATTERY_EFFICIENCY = 0.95  # 充放电效率
    
    # 电价参数 (元/kWh)
    PRICE_PEAK = 1.2  # 峰值电价
    PRICE_VALLEY = 0.3  # 谷值电价
    PRICE_NORMAL = 0.6  # 正常电价
    
    # LSTM模型参数
    LSTM_INPUT_SIZE = 6  # 输入特征数
    LSTM_HIDDEN_SIZE = 64
    LSTM_NUM_LAYERS = 2
    LSTM_OUTPUT_SIZE = 24  # 预测24小时
    LSTM_EPOCHS = 50
    LSTM_BATCH_SIZE = 32
    
    # DQN模型参数
    DQN_STATE_SIZE = 5  # SOC, hour, price, pv, load
    DQN_ACTION_SIZE = 3  # 充电/保持/放电
    DQN_HIDDEN_SIZE = 128
    DQN_BUFFER_SIZE = 10000
    DQN_BATCH_SIZE = 64
    DQN_GAMMA = 0.99
    DQN_LR = 0.001
    DQN_TRAINING_EPISODES = 100
    
    # 自编码器参数
    AE_INPUT_SIZE = 24  # 24小时特征
    AE_HIDDEN_SIZE = 12
    AE_LATENT_SIZE = 4
    AE_THRESHOLD = 0.1  # 异常阈值
    
    # 可视化颜色
    COLORS = {
        'pv': '#F9A825',      # 太阳能黄
        'load': '#1976D2',    # 负荷蓝
        'battery_charge': '#4CAF50',   # 充电绿
        'battery_discharge': '#F44336', # 放电红
        'price': '#9C27B0',   # 电价紫
        'anomaly': '#FF5722'  # 异常橙
    }