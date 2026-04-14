# 集成决策Agent策略说明

## 概述

集成决策Agent融合PPO、A2C、DQN三个深度学习模型的输出，通过10日滚动夏普比率加权投票机制生成最终交易决策。

---

## 核心组件

### 1. ModelPerformanceTracker (性能追踪器)

追踪各模型的滚动性能指标：
- **日收益率记录**: 10日滚动窗口
- **夏普比率计算**: 
  ```
  Sharpe = (Mean(Return) - RiskFree) / Std(Return) * √252
  ```
- **低性能检测**: 连续10日夏普<0.3时触发权重惩罚

### 2. VolatilityMonitor (波动率监测器)

监测市场波动率变化：
- **滚动波动率计算**: 20日回看窗口
- **波动率突增检测**: 
  ```
  VolChange = (RecentVol - HistoricalVol) / HistoricalVol
  触发条件: VolChange > 50%
  ```

### 3. ModelPredictor (模型预测器)

统一模型预测接口：
- 加载PPO/A2C/DQN模型
- DQN离散动作转连续: `action/2`
- 异常处理机制

---

## 集成策略

### 10日滚动夏普比率加权

```python
# 1. 获取各模型夏普比率
sharpes = {
    'ppo': sharpe_ppo,
    'a2c': sharpe_a2c, 
    'dqn': sharpe_dqn
}

# 2. 调整负夏普
adjusted_sharpes = {k: max(v, 0.01) for k, v in sharpes.items()}

# 3. Softmax归一化得权重
total = sum(adjusted_sharpes.values())
weights = {k: v/total for k, v in adjusted_sharpes.items()}

# 4. 加权融合动作
ensemble_action = Σ(weight_i * action_i)
```

### 模型切换机制

#### 机制1: 低性能模型降级
```
条件: 连续10日夏普比率 < 0.3
动作: 该模型权重 × 0.1
```

#### 机制2: 波动率适应
```
触发: 波动率突增 > 50%
调整:
  - PPO权重 × 1.3 (鲁棒性强)
  - A2C权重 × 1.0 (保持不变)
  - DQN权重 × 0.7 (降低)
```

---

## 决策流程

```
┌─────────────────────────────────────────────────────────────┐
│                    集成决策流程                              │
└─────────────────────────────────────────────────────────────┘

  输入: 观察值(obs) + 当前价格(price)
            │
            ▼
  ┌─────────────────────┐
  │ 1. 检查波动率状态    │
  │    - 添加价格到历史  │
  │    - 检测波动率突增  │
  └──────────┬──────────┘
             │
     ┌───────┴───────┐
     ▼               ▼
  高波动率        正常波动率
     │               │
     ▼               ▼
 波动率适应权重   夏普加权权重
     │               │
     └───────┬───────┘
             ▼
  ┌─────────────────────┐
  │ 2. 获取各模型预测    │
  │    - PPO预测        │
  │    - A2C预测        │
  │    - DQN预测        │
  └──────────┬──────────┘
             ▼
  ┌─────────────────────┐
  │ 3. 加权融合          │
  │    action = Σ(wi*ai)│
  └──────────┬──────────┘
             ▼
  ┌─────────────────────┐
  │ 4. 输出决策          │
  │    - 最终动作        │
  │    - 各模型动作      │
  │    - 当前权重        │
  │    - 夏普比率        │
  └─────────────────────┘
```

---

## 配置文件

```json
{
  "ppo_model_path": "模型路径",
  "a2c_model_path": "模型路径",
  "dqn_model_path": "模型路径",
  "rolling_window": 10,
  "sharpe_threshold_low": 0.3,
  "sharpe_penalty_weight": 0.1,
  "volatilty_spike_threshold": 0.5,
  "volatility_lookback": 20,
  "initial_weights": {
    "ppo": 0.33,
    "a2c": 0.33,
    "dqn": 0.34
  }
}
```

---

## 使用方法

### 基本使用

```python
from ensemble_agent import create_ensemble_agent
import numpy as np

# 创建Agent
agent = create_ensemble_agent("ensemble_config.json")

# 交易循环
for price in prices:
    observation = get_observation()  # 获取观察值

    # 集成决策
    decision = agent.ensemble_predict(observation, price)
    action = decision['action']

    # 执行交易
    execute_trade(action)

    # 更新模型性能
    for model in ['ppo', 'a2c', 'dqn']:
        daily_return = calculate_return(model)
        agent.update_performance(model, daily_return)
```

### 获取决策信息

```python
decision = agent.ensemble_predict(obs, price)

# 最终动作 (-1到1)
action = decision['action']

# 各模型原始动作
ppo_action = decision['individual_actions']['ppo']['continuous']
a2c_action = decision['individual_actions']['a2c']['continuous']
dqn_action = decision['individual_actions']['dqn']['continuous']

# 当前权重
weights = decision['weights']

# 夏普比率
sharpes = decision['sharpes']

# 波动率状态
vol_regime = decision['volatility_regime']
```

---

## 输出文件

| 文件 | 说明 |
|------|------|
| `ensemble_config.json` | 集成模型配置文件 |
| `ensemble_agent.py` | 集成决策Agent主代码 |
| `ensemble_example.py` | 使用示例 |
| `ensemble_state.pkl` | 状态保存文件(运行时生成) |

---

## 优势

1. **动态权重调整**: 根据模型近期表现自动调整权重
2. **风险适应**: 高波动率环境下自动调整策略
3. **模型容错**: 单个模型失效时自动降级
4. **夏普优化**: 以夏普比率为目标优化权重分配
5. **可解释性**: 提供完整的决策过程和权重分配

---

## 注意事项

1. 需要至少5日历史数据才能计算有效夏普比率
2. 波动率适应模式需要至少20日价格数据
3. 模型加载失败时会使用随机预测作为fallback
4. 建议定期保存Agent状态以便恢复
