#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
集成决策Agent使用示例
"""

import numpy as np
from ensemble_agent import create_ensemble_agent, EnsembleAgent, EnsembleConfig

# ========== 示例1: 基本使用 ==========
def example_basic_usage():
    """基本使用示例"""
    print("="*60)
    print("示例1: 基本使用")
    print("="*60)

    # 创建Agent
    agent = create_ensemble_agent("/mnt/okcomputer/output/ensemble_config.json")

    # 模拟交易循环
    prices = [100, 101, 102, 99, 98, 100, 103, 105, 104, 102]

    for i, price in enumerate(prices):
        # 1. 获取观察值 (这里使用随机值模拟)
        observation = np.random.randn(10, 10)

        # 2. 集成决策
        decision = agent.ensemble_predict(observation, price)

        # 3. 执行交易 (根据decision['action'])
        action = decision['action']
        if action > 0.3:
            signal = "买入"
        elif action < -0.3:
            signal = "卖出"
        else:
            signal = "持有"

        print(f"Day {i+1}: Price={price}, Action={action:.3f}, Signal={signal}")
        print(f"         Weights: PPO={decision['weights']['ppo']:.3f}, "
              f"A2C={decision['weights']['a2c']:.3f}, DQN={decision['weights']['dqn']:.3f}")

        # 4. 更新模型性能 (假设我们知道每个模型的实际收益)
        for model in ['ppo', 'a2c', 'dqn']:
            # 模拟收益
            daily_return = np.random.normal(0.001, 0.02)
            agent.update_performance(model, daily_return)

# ========== 示例2: 动态权重调整 ==========
def example_dynamic_weights():
    """动态权重调整示例"""
    print("\n" + "="*60)
    print("示例2: 动态权重调整")
    print("="*60)

    agent = create_ensemble_agent()

    # 模拟PPO表现优异
    print("\n模拟PPO表现优异...")
    for _ in range(15):
        agent.update_performance('ppo', 0.02)  # 高收益
        agent.update_performance('a2c', 0.005)
        agent.update_performance('dqn', 0.008)

    state = agent.get_state()
    print(f"夏普比率: {state['sharpes']}")
    print(f"当前权重: {state['current_weights']}")

    # 模拟DQN表现优异
    print("\n模拟DQN表现优异...")
    for _ in range(15):
        agent.update_performance('ppo', 0.005)
        agent.update_performance('a2c', 0.005)
        agent.update_performance('dqn', 0.025)  # 高收益

    state = agent.get_state()
    print(f"夏普比率: {state['sharpes']}")
    print(f"当前权重: {state['current_weights']}")

# ========== 示例3: 波动率适应 ==========
def example_volatility_adaptation():
    """波动率适应示例"""
    print("\n" + "="*60)
    print("示例3: 波动率适应")
    print("="*60)

    agent = create_ensemble_agent()

    # 正常波动率
    print("\n正常波动率期间...")
    prices_normal = [100 + i + np.random.randn()*0.5 for i in range(20)]
    for price in prices_normal:
        agent.check_volatility_regime(price)

    print(f"波动率状态: {agent.volatility_regime}")
    print(f"当前波动率: {agent.volatility_monitor.get_current_volatility():.4f}")

    # 高波动率 (模拟市场崩盘)
    print("\n高波动率期间 (市场波动)...")
    prices_volatile = [120, 110, 100, 90, 85, 95, 105, 100, 90, 80, 75, 85, 95, 100]
    for price in prices_volatile:
        agent.check_volatility_regime(price)

    print(f"波动率状态: {agent.volatility_regime}")
    print(f"当前波动率: {agent.volatility_monitor.get_current_volatility():.4f}")
    print(f"波动率适应模式: {agent.volatility_adaptive_mode}")

    if agent.volatility_adaptive_mode:
        weights = agent.get_volatility_adaptive_weights()
        print(f"适应权重: {weights}")

# ========== 示例4: 保存和加载状态 ==========
def example_save_load():
    """保存和加载状态示例"""
    print("\n" + "="*60)
    print("示例4: 保存和加载状态")
    print("="*60)

    # 创建Agent并运行一段时间
    agent1 = create_ensemble_agent()

    for _ in range(10):
        agent1.update_performance('ppo', np.random.normal(0.001, 0.02))
        agent1.update_performance('a2c', np.random.normal(0.001, 0.02))
        agent1.update_performance('dqn', np.random.normal(0.001, 0.02))

    # 保存状态
    agent1.save_state("/mnt/okcomputer/output/ensemble_state.pkl")

    # 创建新Agent并加载状态
    agent2 = create_ensemble_agent()
    agent2.load_state("/mnt/okcomputer/output/ensemble_state.pkl")

    print("\n状态对比:")
    print(f"Agent1权重: {agent1.current_weights}")
    print(f"Agent2权重: {agent2.current_weights}")


if __name__ == "__main__":
    example_basic_usage()
    example_dynamic_weights()
    example_volatility_adaptation()
    example_save_load()

    print("\n" + "="*60)
    print("✅ 所有示例完成!")
    print("="*60)
