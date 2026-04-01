# AI智慧电网调度模拟系统 - 项目结构

smart_grid_poc/
├── requirements.txt          # 依赖包
├── README.md                 # 项目说明
├── app.py                    # Streamlit主界面
├── config.py                 # 配置文件
├── data_generator.py         # 数据生成器(光伏/负荷/电价)
├── lstm_predictor.py         # LSTM预测模型
├── dqn_scheduler.py          # DQN调度策略
├── anomaly_detector.py       # 自编码器异常检测
├── simulation_engine.py     # 仿真引擎
└── utils/
    └── __init__.py