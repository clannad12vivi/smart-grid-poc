"""
AI智慧电网调度模拟系统 - Streamlit可视化界面
PoC原型演示
"""
import streamlit as st
import pandas as pd
import numpy as np
import sys
import os

# --- 补充缺失的绘图库导入 ---
# 尝试导入新版本，如果失败则导入旧版本
try:
    from plotly.graph_objects import go
    from plotly.subplots import make_subplots
except ImportError:
    # 兼容旧版本 plotly
    import plotly.graph_objs as go
    from plotly.tools import make_subplots


# --- 添加当前目录到路径 (确保能找到自定义模块) ---
sys.path.insert(0, os.path.dirname(__file__))

# --- 导入自定义模块 ---
# 注意：运行此代码前，请确保当前目录下存在以下 .py 文件：
# data_generator.py, lstm_predictor.py, dqn_scheduler.py, anomaly_detector.py, simulation_engine.py, config.py
try:
    from data_generator import DataGenerator
    from lstm_predictor import LSTMPredictor
    from dqn_scheduler import DQNScheduler
    from anomaly_detector import AnomalyDetector
    from simulation_engine import SimulationEngine
    import config
except ImportError as e:
    st.error(f"❌ 缺少必要的自定义模块: {e}\n请确保 data_generator, lstm_predictor 等文件在同一目录下。")
    st.stop()

# ==================== 页面配置 ====================
# 注意：set_page_config 必须是第一个 st 命令
st.set_page_config(
    page_title="AI智慧电网调度系统",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== 自定义样式 ====================
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #424242;
        padding: 0.5rem 0;
    }
    .metric-card {
        background-color: #E3F2FD;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .stMetric {
        background-color: #f0f8ff;
        padding: 10px;
        border-radius: 8px;
    }
    .anomaly-alert {
        background-color: #FFEBEE;
        border-left: 5px solid #F44336;
        padding: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# ==================== 初始化会话状态 ====================
if 'data' not in st.session_state:
    st.session_state.data = None
if 'lstm_model' not in st.session_state:
    st.session_state.lstm_model = None
if 'dqn_scheduler' not in st.session_state:
    st.session_state.dqn_scheduler = None
if 'anomaly_detector' not in st.session_state:
    st.session_state.anomaly_detector = None
if 'simulation_result' not in st.session_state:
    st.session_state.simulation_result = None


# ==================== 辅助函数 ====================
@st.cache_data(ttl=3600)
def generate_data(num_days: int):
    """生成模拟数据"""
    gen = DataGenerator(num_days=num_days)
    return gen.generate_all_data()


def plot_pv_load_prediction(historical_pv, historical_load, pred_pv, pred_load, hours=24):
    """绘制预测结果对比图"""
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('光伏出力预测', '负荷需求预测'),
        vertical_spacing=0.15
    )

    # 光伏预测
    hours_range = list(range(hours))
    fig.add_trace(go.Scatter(
        x=hours_range,
        y=historical_pv[-hours:],
        mode='lines+markers',
        name='历史数据',
        line=dict(color='#FFC107')
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=hours_range,
        y=pred_pv,
        mode='lines+markers',
        name='LSTM预测',
        line=dict(color='#FF9800', dash='dash')
    ), row=1, col=1)

    # 负荷预测
    fig.add_trace(go.Scatter(
        x=hours_range,
        y=historical_load[-hours:],
        mode='lines+markers',
        name='历史数据',
        line=dict(color='#2196F3')
    ), row=2, col=1)

    fig.add_trace(go.Scatter(
        x=hours_range,
        y=pred_load,
        mode='lines+markers',
        name='LSTM预测',
        line=dict(color='#1976D2', dash='dash')
    ), row=2, col=1)

    fig.update_layout(
        height=500,
        showlegend=True,
        template='plotly_white'
    )

    return fig


def plot_simulation_results(df: pd.DataFrame):
    """绘制仿真结果"""
    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=('功率曲线', '储能SOC状态', '成本累积'),
        vertical_spacing=0.1,
        shared_xaxes=True
    )

    hours = list(range(len(df)))

    # 功率曲线
    fig.add_trace(go.Scatter(
        x=hours, y=df['pv_output'],
        name='光伏出力',
        line=dict(color='#FFC107'),
        fill='tozeroy'
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=hours, y=df['load_demand'],
        name='负荷需求',
        line=dict(color='#2196F3'),
        fill='tozeroy'
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=hours, y=df['battery_power'],
        name='电池功率',
        line=dict(color='#4CAF50'),
        fill='tozeroy'
    ), row=1, col=1)

    # SOC
    fig.add_trace(go.Scatter(
        x=hours, y=[s * 100 for s in df['soc']],
        name='SOC (%)',
        line=dict(color='#9C27B0'),
        fill='tozeroy'
    ), row=2, col=1)

    # 成本
    fig.add_trace(go.Scatter(
        x=hours, y=df['cumulative_cost'],
        name='累积成本',
        line=dict(color='#F44336')
    ), row=3, col=1)

    fig.update_layout(
        height=700,
        showlegend=True,
        template='plotly_white'
    )

    return fig


def plot_anomaly_detection(results: list, threshold: float):
    """绘制异常检测结果"""
    fig = go.Figure()

    days = [r['day'] for r in results]
    errors = [r['reconstruction_error'] for r in results]
    scores = [r['anomaly_score'] for r in results]

    # 重构误差
    fig.add_trace(go.Scatter(
        x=days, y=errors,
        mode='lines+markers',
        name='重构误差',
        line=dict(color='#2196F3')
    ))

    # 阈值线
    fig.add_trace(go.Scatter(
        x=days, y=[threshold] * len(days),
        mode='lines',
        name='阈值',
        line=dict(color='#F44336', dash='dash')
    ))

    # 标记异常点
    anomaly_days = [r['day'] for r in results if r['is_anomaly']]
    anomaly_scores = [r['anomaly_score'] for r in results if r['is_anomaly']]

    if anomaly_days:
        fig.add_trace(go.Scatter(
            x=anomaly_days, y=anomaly_scores,
            mode='markers',
            name='异常',
            marker=dict(color='#FF5722', size=12, symbol='x')
        ))

    fig.update_layout(
        title='异常检测结果',
        xaxis_title='天数',
        yaxis_title='异常分数',
        template='plotly_white',
        height=400
    )

    return fig


def plot_price_periods(df: pd.DataFrame):
    """绘制电价时段分析"""
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('电价曲线', '峰谷平分布')
    )

    hours = list(range(len(df)))

    # 电价曲线
    colors = {
        'peak': '#F44336',
        'normal': '#FFC107',
        'valley': '#4CAF50'
    }

    for period, color in colors.items():
        mask = df['price_period'] == period
        if mask.any():
            fig.add_trace(go.Scatter(
                x=[i for i, m in enumerate(mask) if m],
                y=df.loc[mask, 'electricity_price'],
                mode='markers',
                name=period,
                marker=dict(color=color)
            ), row=1, col=1)

    # 分布饼图
    period_counts = df['price_period'].value_counts()
    fig.add_trace(go.Pie(
        labels=period_counts.index,
        values=period_counts.values,
        marker_colors=[colors[p] for p in period_counts.index]
    ), row=2, col=1)

    fig.update_layout(
        height=500,
        showlegend=True,
        template='plotly_white'
    )

    return fig


# ==================== 侧边栏 ====================
with st.sidebar:
    st.markdown("## ⚙️ 系统设置")

    num_days = st.slider(
        "模拟天数",
        min_value=7,
        max_value=90,
        value=30,
        help="生成模拟数据的天数"
    )

    st.markdown("---")

    st.markdown("### 📊 模型参数")

    # 这里添加了 try-except 防止 config 不存在时报错
    try:
        default_pv = config.Config.PV_INSTALL_CAPACITY
        default_bat = config.Config.BATTERY_CAPACITY
    except AttributeError:
        default_pv = 100
        default_bat = 200

    pv_capacity = st.slider(
        "光伏装机容量",
        min_value=50,
        max_value=200,
        value=default_pv
    )

    battery_capacity = st.slider(
        "储能容量",
        min_value=100,
        max_value=500,
        value=default_bat
    )

    st.markdown("---")

    st.markdown("### 🎯 竞赛信息")
    st.info("""
    **AI智慧电网调度模拟系统**
    
    包含模块:
    - 📈 LSTM 预测
    - 🧠 DQN 调度
    - 🔍 异常检测
    """)

    st.markdown("---")
    st.markdown("### 📝 使用说明")
    st.markdown("""
    1. 在侧边栏设置参数
    2. 点击各模块按钮查看详情
    3. 查看可视化分析结果
    """)


# ==================== 主页面 ====================
st.markdown('<h1 class="main-header">⚡ AI智慧电网调度模拟系统</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align:center;color:#666;">大学生竞赛 PoC 原型 | 光伏预测 · 储能调度 · 异常检测</p>', unsafe_allow_html=True)

# ==================== 数据概览 ====================
with st.expander("📋 数据概览", expanded=True):
    col1, col2, col3, col4 = st.columns(4)

    if st.button("🔄 生成新数据", use_container_width=True):
        with st.spinner("正在生成模拟数据..."):
            st.session_state.data = generate_data(num_days)
        st.rerun()

    if st.session_state.data is None:
        with st.spinner("首次加载数据..."):
            st.session_state.data = generate_data(num_days)

    df = st.session_state.data

    # 防止 df 为 None 时报错
    if df is not None:
        with col1:
            st.metric("总数据点", len(df), f"{num_days}天 × 24小时")
        with col2:
            st.metric("平均光伏出力", f"{df['pv_output'].mean():.1f} kW")
        with col3:
            st.metric("平均负荷需求", f"{df['load_demand'].mean():.1f} kW")
        with col4:
            st.metric("平均电价", f"{df['electricity_price'].mean():.3f} 元/kWh")


# ==================== 选项卡 ====================
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 光伏/负荷预测 (LSTM)",
    "🔋 储能调度 (DQN)",
    "🔍 异常检测",
    "🎯 仿真综合分析"
])

# ==================== Tab 1: LSTM 预测 ====================
with tab1:
    st.markdown('<h2 class="sub-header">LSTM 时序预测模型</h2>', unsafe_allow_html=True)
    st.markdown("""
    **模型说明**: 使用双层 LSTM 神经网络预测未来24小时的光伏出力和负荷需求。
    输入为过去24小时的历史数据，输出为接下来24小时的预测值。
    """)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("### ⚡ 预测参数")
        lookback = st.slider("历史窗口长度", 12, 72, 24)
        epochs = st.slider("训练轮数", 10, 100, 50)

        if st.button("🚀 训练 LSTM 模型", type="primary", use_container_width=True):
            with st.spinner("正在训练 LSTM 模型，请稍候..."):
                try:
                    predictor = LSTMPredictor(input_size=lookback)
                    history = predictor.train(
                        df['pv_output'].values,
                        df['load_demand'].values,
                        epochs=epochs,
                        verbose=False
                    )
                    st.session_state.lstm_model = predictor

                    st.success("✅ LSTM 模型训练完成！")
                    st.balloons()
                except Exception as e:
                    st.error(f"训练失败: {str(e)}")

    with col2:
        st.markdown("### 📊 预测结果")

        if st.session_state.lstm_model is None:
            st.info("👆 请先训练 LSTM 模型")
        else:
            predictor = st.session_state.lstm_model

            # 获取最后24小时数据
            last_24_pv = df['pv_output'].values[-lookback:]
            last_24_load = df['load_demand'].values[-lookback:]

            # 预测
            pred_pv, pred_load = predictor.predict(last_24_pv, last_24_load)

            # 绘制预测图
            fig = plot_pv_load_prediction(
                last_24_pv, last_24_load,
                pred_pv, pred_load,
                hours=24
            )
            st.plotly_chart(fig, use_container_width=True)

            # 预测统计
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**光伏预测统计**")
                st.write(f"- 预测均值: {pred_pv.mean():.2f} kW")
                st.write(f"- 预测范围: [{pred_pv.min():.2f}, {pred_pv.max():.2f}] kW")
            with col_b:
                st.markdown("**负荷预测统计**")
                st.write(f"- 预测均值: {pred_load.mean():.2f} kW")
                st.write(f"- 预测范围: [{pred_load.min():.2f}, {pred_load.max():.2f}] kW")


# ==================== Tab 2: DQN 调度 ====================
with tab2:
    st.markdown('<h2 class="sub-header">DQN 强化学习储能调度</h2>', unsafe_allow_html=True)
    st.markdown("""
    **模型说明**: 使用深度Q网络(DQN)学习最优的储能充放电策略。
    状态包含: SOC、时段、电价、光伏、负荷
    动作空间: {0: 充电, 1: 保持, 2: 放电}
    奖励函数: 最小化购电成本 + SOC约束惩罚
    """)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("### 🔋 调度参数")
        dqn_episodes = st.slider("训练轮数", 20, 200, 100)

        strategy = st.radio("调度策略", ["DQN策略", "规则策略", "对比分析"])

        if st.button("🚀 开始调度优化", type="primary", use_container_width=True):
            with st.spinner("正在训练 DQN 调度器..."):
                try:
                    pv_data = df['pv_output'].values
                    load_data = df['load_demand'].values
                    price_data = df['electricity_price'].values

                    if strategy in ["DQN策略", "对比分析"]:
                        scheduler = DQNScheduler(pv_data, load_data, price_data)
                        dqn_result = scheduler.train(episodes=dqn_episodes, verbose=False)
                        st.session_state.dqn_scheduler = scheduler

                    if strategy in ["规则策略", "对比分析"]:
                        rule_scheduler = DQNScheduler(pv_data, load_data, price_data)
                        rule_result = rule_scheduler.get_rule_based_schedule()
                        st.session_state.rule_result = rule_result

                    st.success("✅ 调度优化完成！")
                    st.rerun()
                except Exception as e:
                    st.error(f"优化失败: {str(e)}")

    with col2:
        st.markdown("### 📈 调度结果")

        engine = SimulationEngine()

        if strategy == "DQN策略" and st.session_state.dqn_scheduler:
            actions = st.session_state.dqn_scheduler.env.history['actions']
            result_df = engine.run_simulation(
                df['pv_output'].values,
                df['load_demand'].values,
                df['electricity_price'].values,
                actions=actions
            )

            st.markdown(f"**总成本**: {engine.total_cost:.2f} 元")

        elif strategy == "规则策略" and 'rule_result' in st.session_state:
            result_df = engine.run_simulation(
                df['pv_output'].values,
                df['load_demand'].values,
                df['electricity_price'].values,
                actions=st.session_state.rule_result['actions']
            )

            st.markdown(f"**总成本**: {st.session_state.rule_result['total_cost']:.2f} 元")

        elif strategy == "对比分析":
            comparison = engine.compare_strategies(
                df['pv_output'].values,
                df['load_demand'].values,
                df['electricity_price'].values,
                dqn_actions=st.session_state.dqn_scheduler.env.history['actions'] if st.session_state.dqn_scheduler else None
            )

            st.dataframe(comparison, use_container_width=True)

            # 绘制对比柱状图
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=comparison['strategy'],
                y=comparison['total_cost'],
                marker_color=['#F44336', '#FFC107', '#4CAF50'][:len(comparison)]
            ))
            fig.update_layout(
                title='调度策略成本对比',
                yaxis_title='总成本 (元)',
                template='plotly_white',
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info("👆 请先运行调度优化")


# ==================== Tab 3: 异常检测 ====================
with tab3:
    st.markdown('<h2 class="sub-header">自编码器异常检测</h2>', unsafe_allow_html=True)
    st.markdown("""
    **模型说明**: 使用变分自编码器(VAE)学习正常电网运行模式。
    通过计算输入与重构输出的误差检测异常。
    误差超过阈值的样本被标记为异常。
    """)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("### 🔍 检测参数")
        ae_epochs = st.slider("训练轮数", 50, 200, 100)
        threshold_percentile = st.slider("异常阈值百分位", 85, 99, 95)

        inject_anomaly = st.checkbox("注入测试异常", value=True)

        if st.button("🚀 训练检测模型", type="primary", use_container_width=True):
            with st.spinner("正在训练异常检测模型..."):
                try:
                    detector = AnomalyDetector()
                    train_result = detector.train(
                        df['pv_output'].values,
                        df['load_demand'].values,
                        df['electricity_price'].values,
                        epochs=ae_epochs,
                        verbose=False
                    )

                    # 检测结果
                    if inject_anomaly:
                        pv_anomaly, load_anomaly, _ = detector.inject_anomalies(
                            df['pv_output'].values,
                            df['load_demand'].values,
                            anomaly_type='spike'
                        )
                        results = detector.detect(
                            pv_anomaly, load_anomaly,
                            df['electricity_price'].values
                        )
                    else:
                        results = detector.detect(
                            df['pv_output'].values,
                            df['load_demand'].values,
                            df['electricity_price'].values
                        )

                    st.session_state.anomaly_detector = detector
                    st.session_state.anomaly_results = results
                    st.session_state.threshold = train_result['threshold']

                    st.success("✅ 异常检测模型训练完成！")
                except Exception as e:
                    st.error(f"训练失败: {str(e)}")

    with col2:
        st.markdown("### 📊 检测结果")

        if 'anomaly_results' not in st.session_state:
            st.info("👆 请先训练异常检测模型")
        else:
            results = st.session_state.anomaly_results
            threshold = st.session_state.threshold

            # 统计
            total_days = len(results)
            anomaly_days = sum(1 for r in results if r['is_anomaly'])

            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("分析天数", total_days)
            with col_b:
                st.metric("检测异常", anomaly_days, delta="⚠️" if anomaly_days > 0 else "✓")
            with col_c:
                st.metric("检测率", f"{anomaly_days/total_days*100:.1f}%")

            # 绘制检测图
            fig = plot_anomaly_detection(results, threshold)
            st.plotly_chart(fig, use_container_width=True)

            # 异常详情
            if anomaly_days > 0:
                st.markdown("### ⚠️ 异常详情")
                anomaly_df = pd.DataFrame([
                    {
                        '天数': r['day'] + 1,
                        '重构误差': f"{r['reconstruction_error']:.6f}",
                        '异常分数': f"{r['anomaly_score']:.2f}",
                        '状态': '⚠️ 异常' if r['is_anomaly'] else '✓ 正常'
                    }
                    for r in results
                ])
                st.dataframe(
                    anomaly_df[anomaly_df['状态'] == '⚠️ 异常'],
                    use_container_width=True
                )


# ==================== Tab 4: 综合仿真 ====================
with tab4:
    st.markdown('<h2 class="sub-header">综合仿真分析</h2>', unsafe_allow_html=True)

    # 完整流程
    if st.button("🚀 运行完整仿真", type="primary", use_container_width=True):
        with st.spinner("正在运行综合仿真..."):
            try:
                pv_data = df['pv_output'].values
                load_data = df['load_demand'].values
                price_data = df['electricity_price'].values

                # 1. LSTM预测
                st.info("📈 步骤1: LSTM预测")
                predictor = LSTMPredictor(input_size=24)
                predictor.train(pv_data, load_data, epochs=30, verbose=False)
                pred_pv, pred_load = predictor.predict(pv_data[-24:], load_data[-24:])

                # 2. DQN调度
                st.info("🔋 步骤2: DQN储能调度")
                scheduler = DQNScheduler(pv_data, load_data, price_data)
                dqn_result = scheduler.train(episodes=50, verbose=False)

                # 3. 异常检测
                st.info("🔍 步骤3: 异常检测")
                detector = AnomalyDetector()
                detector.train(pv_data, load_data, price_data, epochs=50, verbose=False)
                anomaly_results = detector.detect(pv_data, load_data, price_data)

                # 4. 运行仿真
                st.info("⚡ 步骤4: 运行仿真引擎")
                engine = SimulationEngine()
                result_df = engine.run_simulation(
                    pv_data, load_data, price_data,
                    actions=dqn_result['actions'],
                    anomaly_scores=[r['anomaly_score'] for r in anomaly_results]
                )

                st.session_state.simulation_result = {
                    'df': result_df,
                    'stats': engine.get_statistics(),
                    'dqn_cost': dqn_result['total_cost'],
                    'anomaly_count': sum(1 for r in anomaly_results if r['is_anomaly'])
                }

                st.success("✅ 综合仿真完成！")
                st.rerun()

            except Exception as e:
                st.error(f"仿真失败: {str(e)}")
                import traceback
                st.code(traceback.format_exc())

    if st.session_state.simulation_result:
        result = st.session_state.simulation_result
        df_sim = result['df']
        stats = result['stats']

        # 关键指标
        st.markdown("### 📊 关键性能指标")

        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("总成本", f"{stats['total_cost']:.2f} 元")
        with col2:
            st.metric("度电成本", f"{stats['avg_cost_per_hour']:.3f} 元/kWh")
        with col3:
            st.metric("光伏利用率", f"{stats['pv_utilization']*100:.1f}%")
        with col4:
            st.metric("峰谷削减", f"{stats['peak_shaving']:.1f} kW")
        with col5:
            st.metric("异常时段", f"{stats['anomaly_hours']}")

        # 仿真图表
        st.markdown("### ⚡ 仿真运行曲线")
        fig = plot_simulation_results(df_sim)
        st.plotly_chart(fig, use_container_width=True)

        # 电价分析
        st.markdown("### 💰 电价时段分析")
        fig_price = plot_price_periods(df)
        st.plotly_chart(fig_price, use_container_width=True)

        # 导出数据
        st.markdown("### 📥 数据导出")

        csv = df_sim.to_csv(index=False)
        st.download_button(
            label="📥 下载仿真结果CSV",
            data=csv,
            file_name="simulation_result.csv",
            mime="text/csv",
            use_container_width=True
        )

        # 详细统计
        st.markdown("### 📋 详细统计")
        st.dataframe(pd.DataFrame([stats]), use_container_width=True)

    else:
        st.info("👆 点击上方按钮运行完整综合仿真")


# ==================== 页脚 ====================
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#999;">
    <p>AI智慧电网调度模拟系统 | PoC原型 | 大学生竞赛项目</p>
    <p>技术栈: PyTorch + Stable-Baselines3 + Streamlit + Plotly</p>
</div>
""", unsafe_allow_html=True)
