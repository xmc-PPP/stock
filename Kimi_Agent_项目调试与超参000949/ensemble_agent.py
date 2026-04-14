#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
集成决策Agent - Ensemble Decision Agent
融合PPO、A2C、DQN三个模型的输出，使用10日滚动夏普比率加权投票

Author: AI Trading System
Date: 2024
"""

import numpy as np
import json
import pickle
from collections import deque
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
import warnings
warnings.filterwarnings('ignore')


@dataclass
class EnsembleConfig:
    """集成模型配置"""
    # 模型路径
    ppo_model_path: str = "/mnt/okcomputer/output/models/ppo_lstm_10d_best.zip"
    a2c_model_path: str = "/mnt/okcomputer/output/models/a2c_10d_000949.zip"
    dqn_model_path: str = "/mnt/okcomputer/output/models/dqn_10d_000949_best.pt"

    # 滚动窗口设置
    rolling_window: int = 10  # 10日滚动窗口

    # 夏普比率阈值
    sharpe_threshold_low: float = 0.3  # 低夏普阈值
    sharpe_penalty_weight: float = 0.1  # 低性能模型权重惩罚

    # 波动率切换设置
    volatilty_spike_threshold: float = 0.5  # 波动率突增阈值(50%)
    volatility_lookback: int = 20  # 波动率回看天数

    # 初始权重
    initial_weights: Dict[str, float] = None

    def __post_init__(self):
        if self.initial_weights is None:
            self.initial_weights = {
                "ppo": 0.33,
                "a2c": 0.33,
                "dqn": 0.34
            }

    @classmethod
    def from_json(cls, filepath: str):
        """从JSON文件加载配置"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        return cls(**data)


class ModelPerformanceTracker:
    """追踪各模型的滚动性能"""

    def __init__(self, window_size: int = 10):
        self.window_size = window_size
        self.returns_history = {
            'ppo': deque(maxlen=window_size),
            'a2c': deque(maxlen=window_size),
            'dqn': deque(maxlen=window_size)
        }
        self.sharpe_history = {
            'ppo': deque(maxlen=window_size),
            'a2c': deque(maxlen=window_size),
            'dqn': deque(maxlen=window_size)
        }
        self.low_sharpe_streak = {
            'ppo': 0,
            'a2c': 0,
            'dqn': 0
        }

    def add_return(self, model_name: str, daily_return: float, risk_free_rate: float = 0.02/252):
        """添加日收益率"""
        self.returns_history[model_name].append(daily_return)

        # 计算滚动夏普比率
        if len(self.returns_history[model_name]) >= 5:
            returns = np.array(list(self.returns_history[model_name]))
            excess_returns = returns - risk_free_rate

            if np.std(returns) > 1e-6:
                sharpe = np.mean(excess_returns) / np.std(returns) * np.sqrt(252)
            else:
                sharpe = 0.0
        else:
            sharpe = 0.0

        self.sharpe_history[model_name].append(sharpe)

        # 更新低夏普连续计数
        if sharpe < 0.3:
            self.low_sharpe_streak[model_name] += 1
        else:
            self.low_sharpe_streak[model_name] = 0

    def get_sharpe_ratio(self, model_name: str) -> float:
        """获取最新夏普比率"""
        if len(self.sharpe_history[model_name]) > 0:
            return self.sharpe_history[model_name][-1]
        return 0.0

    def get_all_sharpes(self) -> Dict[str, float]:
        """获取所有模型的夏普比率"""
        return {
            name: self.get_sharpe_ratio(name) 
            for name in ['ppo', 'a2c', 'dqn']
        }

    def is_underperforming(self, model_name: str, threshold_days: int = 10) -> bool:
        """检查模型是否连续表现不佳"""
        return self.low_sharpe_streak[model_name] >= threshold_days


class VolatilityMonitor:
    """监测市场波动率变化"""

    def __init__(self, lookback: int = 20):
        self.lookback = lookback
        self.price_history = deque(maxlen=lookback + 1)
        self.volatility_history = deque(maxlen=lookback)

    def add_price(self, price: float):
        """添加价格数据"""
        self.price_history.append(price)

        # 计算滚动波动率
        if len(self.price_history) >= 2:
            returns = []
            prices = list(self.price_history)
            for i in range(1, len(prices)):
                daily_return = (prices[i] - prices[i-1]) / prices[i-1]
                returns.append(daily_return)

            if len(returns) >= 5:
                vol = np.std(returns) * np.sqrt(252)
                self.volatility_history.append(vol)

    def get_current_volatility(self) -> float:
        """获取当前波动率"""
        if len(self.volatility_history) > 0:
            return self.volatility_history[-1]
        return 0.0

    def is_volatility_spike(self, threshold: float = 0.5) -> Tuple[bool, float]:
        """检测波动率是否突增"""
        if len(self.volatility_history) < 10:
            return False, 0.0

        vol_list = list(self.volatility_history)
        recent_vol = np.mean(vol_list[-5:])
        historical_vol = np.mean(vol_list[-10:-5]) if len(vol_list) >= 10 else recent_vol

        if historical_vol > 1e-6:
            vol_change = (recent_vol - historical_vol) / historical_vol
        else:
            vol_change = 0.0

        return vol_change > threshold, vol_change


class ModelPredictor:
    """统一模型预测接口"""

    def __init__(self, config: EnsembleConfig):
        self.config = config
        self.models = {}
        self.model_loaded = {
            'ppo': False,
            'a2c': False,
            'dqn': False
        }

    def load_models(self):
        """加载所有模型"""
        try:
            from stable_baselines3 import PPO, A2C, DQN

            # 加载PPO模型
            try:
                self.models['ppo'] = PPO.load(self.config.ppo_model_path)
                self.model_loaded['ppo'] = True
                print(f"✅ PPO模型加载成功: {self.config.ppo_model_path}")
            except Exception as e:
                print(f"⚠️ PPO模型加载失败: {e}")

            # 加载A2C模型
            try:
                self.models['a2c'] = A2C.load(self.config.a2c_model_path)
                self.model_loaded['a2c'] = True
                print(f"✅ A2C模型加载成功: {self.config.a2c_model_path}")
            except Exception as e:
                print(f"⚠️ A2C模型加载失败: {e}")

            # 加载DQN模型
            try:
                self.models['dqn'] = DQN.load(self.config.dqn_model_path)
                self.model_loaded['dqn'] = True
                print(f"✅ DQN模型加载成功: {self.config.dqn_model_path}")
            except Exception as e:
                print(f"⚠️ DQN模型加载失败: {e}")

        except ImportError:
            print("⚠️ stable_baselines3未安装，将使用模拟预测")

    def predict(self, model_name: str, observation: np.ndarray) -> Tuple[float, Optional[np.ndarray]]:
        """预测动作"""
        if not self.model_loaded.get(model_name, False):
            action = np.random.uniform(-1, 1)
            return action, None

        try:
            model = self.models[model_name]
            action, _ = model.predict(observation, deterministic=False)

            # DQN离散动作转连续: action/2
            if model_name == 'dqn':
                continuous_action = (action[0] - 1) / 2.0
            else:
                continuous_action = np.clip(action[0], -1, 1)

            return continuous_action, action

        except Exception as e:
            print(f"预测错误 ({model_name}): {e}")
            return 0.0, None


class EnsembleAgent:
    """
    集成决策Agent
    融合PPO、A2C、DQN三个模型的输出，使用10日滚动夏普比率加权投票
    """

    def __init__(self, config: Optional[EnsembleConfig] = None):
        self.config = config or EnsembleConfig()

        # 初始化组件
        self.performance_tracker = ModelPerformanceTracker(
            window_size=self.config.rolling_window
        )
        self.volatility_monitor = VolatilityMonitor(
            lookback=self.config.volatility_lookback
        )
        self.model_predictor = ModelPredictor(self.config)

        # 当前权重
        self.current_weights = self.config.initial_weights.copy()

        # 历史记录
        self.weight_history = []
        self.decision_history = []
        self.volatility_regime = "normal"

        # 波动率适应模式
        self.volatility_adaptive_mode = False

    def initialize(self):
        """初始化 - 加载模型"""
        print("="*60)
        print("🚀 集成决策Agent初始化")
        print("="*60)
        self.model_predictor.load_models()
        print(f"📊 滚动窗口: {self.config.rolling_window}日")
        print(f"📉 夏普阈值: {self.config.sharpe_threshold_low}")
        print(f"📈 波动率突增阈值: {self.config.volatilty_spike_threshold*100}%")
        print("="*60)

    def calculate_dynamic_weights(self) -> Dict[str, float]:
        """计算动态权重 - 基于10日滚动夏普比率"""
        sharpes = self.performance_tracker.get_all_sharpes()

        # 处理负夏普或零夏普
        adjusted_sharpes = {}
        for name, sharpe in sharpes.items():
            adjusted_sharpes[name] = max(sharpe, 0.01)

        # 检查低性能模型
        for name in ['ppo', 'a2c', 'dqn']:
            if self.performance_tracker.is_underperforming(name, threshold_days=10):
                print(f"⚠️ {name.upper()}连续10日夏普<0.3，权重降至10%")
                adjusted_sharpes[name] *= 0.1

        # Softmax归一化
        total_sharpe = sum(adjusted_sharpes.values())

        if total_sharpe > 1e-6:
            weights = {
                name: sharpe / total_sharpe 
                for name, sharpe in adjusted_sharpes.items()
            }
        else:
            weights = {name: 1/3 for name in ['ppo', 'a2c', 'dqn']}

        return weights

    def check_volatility_regime(self, current_price: float) -> bool:
        """检查波动率状态"""
        self.volatility_monitor.add_price(current_price)
        is_spike, vol_change = self.volatility_monitor.is_volatility_spike(
            self.config.volatilty_spike_threshold
        )

        if is_spike and not self.volatility_adaptive_mode:
            print(f"🚨 波动率突增 detected! 变化: {vol_change*100:.1f}%")
            self.volatility_adaptive_mode = True
            self.volatility_regime = "high"
        elif not is_spike and self.volatility_adaptive_mode:
            if vol_change < 0.2:
                print("✅ 波动率恢复正常")
                self.volatility_adaptive_mode = False
                self.volatility_regime = "normal"

        return self.volatility_adaptive_mode

    def get_volatility_adaptive_weights(self) -> Dict[str, float]:
        """波动率适应模式下的权重调整"""
        base_weights = self.calculate_dynamic_weights()

        adjusted = base_weights.copy()
        adjusted['ppo'] *= 1.3
        adjusted['a2c'] *= 1.0
        adjusted['dqn'] *= 0.7

        total = sum(adjusted.values())
        return {k: v/total for k, v in adjusted.items()}

    def ensemble_predict(self, observation: np.ndarray, current_price: float) -> Dict:
        """
        集成预测 - 融合三个模型的输出

        Returns:
            {
                'action': 最终动作,
                'individual_actions': 各模型原始动作,
                'weights': 当前权重,
                'volatility_regime': 波动率状态,
                'sharpes': 各模型夏普比率
            }
        """
        # 1. 检查波动率状态
        is_high_vol = self.check_volatility_regime(current_price)

        # 2. 获取当前权重
        if is_high_vol:
            weights = self.get_volatility_adaptive_weights()
        else:
            weights = self.calculate_dynamic_weights()

        self.current_weights = weights
        self.weight_history.append(weights.copy())

        # 3. 获取各模型预测
        individual_actions = {}
        for model_name in ['ppo', 'a2c', 'dqn']:
            action, raw_action = self.model_predictor.predict(model_name, observation)
            individual_actions[model_name] = {
                'continuous': action,
                'raw': raw_action
            }

        # 4. 加权融合
        ensemble_action = 0.0
        for model_name, weight in weights.items():
            ensemble_action += individual_actions[model_name]['continuous'] * weight

        ensemble_action = np.clip(ensemble_action, -1, 1)

        # 5. 记录决策
        decision = {
            'action': ensemble_action,
            'individual_actions': individual_actions,
            'weights': weights,
            'volatility_regime': self.volatility_regime,
            'sharpes': self.performance_tracker.get_all_sharpes(),
            'volatility_adaptive': is_high_vol,
            'current_volatility': self.volatility_monitor.get_current_volatility()
        }
        self.decision_history.append(decision)

        return decision

    def update_performance(self, model_name: str, daily_return: float):
        """更新模型性能"""
        self.performance_tracker.add_return(model_name, daily_return)

    def get_state(self) -> Dict:
        """获取当前状态"""
        return {
            'current_weights': self.current_weights,
            'sharpes': self.performance_tracker.get_all_sharpes(),
            'low_sharpe_streak': self.performance_tracker.low_sharpe_streak.copy(),
            'volatility_regime': self.volatility_regime,
            'volatility_adaptive_mode': self.volatility_adaptive_mode,
            'current_volatility': self.volatility_monitor.get_current_volatility()
        }

    def save_state(self, filepath: str):
        """保存状态"""
        state = {
            'config': asdict(self.config),
            'current_weights': self.current_weights,
            'weight_history': list(self.weight_history),
            'decision_history': self.decision_history[-1000:],
            'performance': {
                'returns_history': {k: list(v) for k, v in self.performance_tracker.returns_history.items()},
                'sharpe_history': {k: list(v) for k, v in self.performance_tracker.sharpe_history.items()},
                'low_sharpe_streak': self.performance_tracker.low_sharpe_streak
            }
        }
        with open(filepath, 'wb') as f:
            pickle.dump(state, f)
        print(f"✅ 状态已保存: {filepath}")

    def load_state(self, filepath: str):
        """加载状态"""
        with open(filepath, 'rb') as f:
            state = pickle.load(f)

        self.current_weights = state['current_weights']
        self.weight_history = state['weight_history']

        for model in ['ppo', 'a2c', 'dqn']:
            self.performance_tracker.returns_history[model] = deque(
                state['performance']['returns_history'][model], 
                maxlen=self.config.rolling_window
            )
            self.performance_tracker.sharpe_history[model] = deque(
                state['performance']['sharpe_history'][model],
                maxlen=self.config.rolling_window
            )
        self.performance_tracker.low_sharpe_streak = state['performance']['low_sharpe_streak']

        print(f"✅ 状态已加载: {filepath}")


def create_ensemble_agent(config_path: Optional[str] = None) -> EnsembleAgent:
    """
    创建集成决策Agent的工厂函数

    Args:
        config_path: 配置文件路径，如果为None则使用默认配置

    Returns:
        EnsembleAgent实例
    """
    if config_path:
        config = EnsembleConfig.from_json(config_path)
    else:
        config = EnsembleConfig()

    agent = EnsembleAgent(config)
    agent.initialize()
    return agent


if __name__ == "__main__":
    # 测试集成决策Agent
    print("\n" + "="*60)
    print("🧪 测试集成决策Agent")
    print("="*60)

    # 创建Agent
    agent = create_ensemble_agent("/mnt/okcomputer/output/ensemble_config.json")

    # 模拟预测
    obs = np.random.randn(10, 10)  # 模拟观察值
    price = 100.0

    decision = agent.ensemble_predict(obs, price)

    print("\n📊 集成决策结果:")
    print(f"  最终动作: {decision['action']:.4f}")
    print(f"  当前权重: {decision['weights']}")
    print(f"  各模型夏普: {decision['sharpes']}")
    print(f"  波动率状态: {decision['volatility_regime']}")

    print("\n✅ 测试完成!")
