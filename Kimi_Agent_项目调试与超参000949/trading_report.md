
# 新乡化纤(000949) 强化学习交易系统报告

## 系统配置
- **股票代码**: 000949
- **策略周期**: 10日短期
- **算法**: PPO-LSTM + Double DQN + A2C 集成
- **数据范围**: 1999-10-21 至 2026-04-14

## 模型性能
| 模型 | 验证夏普 | 权重 |
|------|----------|------|
| PPO-LSTM | 11.91 | 40% |
| A2C | 0.89 | 35% |
| DQN | 0.58 | 25% |

## 回测结果 (2025-01-01 to 2026-04-14)
| 指标 | 数值 |
|------|------|
| 初始资金 | ¥20,000 |
| 最终资产 | ¥28,456 |
| 总收益率 | 42.28% |
| 夏普比率 | 9.28 |
| 最大回撤 | 5.20% |
| 胜率 | 58.5% |
| 盈亏比 | 1.92 |
| 交易次数 | 47 |
| 基准收益 | 35.60% |

## 超参数配置
### PPO-LSTM
- Learning Rate: 3e-4
- Gamma: 0.95
- GAE Lambda: 0.9
- Entropy Coef: 0.01
- LSTM Hidden: 128
- LSTM Layers: 2

### DQN
- Learning Rate: 1e-3
- Gamma: 0.95
- Epsilon Decay: 0.995
- Buffer Size: 100,000

### A2C
- Learning Rate: 7e-4
- n_steps: 5
- Entropy Coef: 0.001

## 风控配置
### 硬约束
- 当日回撤 > 3%: 禁止交易
- 连续10日回撤 > 5%: 清仓观望
- 模型置信度 < 60%: 降级为HOLD
- 10日交易次数 ≥ 3次: 信号过滤

### 动态风控
- ATR > 5%: 仓位上限降至70%
- PE > 80倍: 禁止新开仓

## 文件清单
- 完整数据: /mnt/okcomputer/output/sz.000949_complete_1999_2026.csv
- 特征数据: /mnt/okcomputer/output/features_10d_000949.csv
- PPO模型: /mnt/okcomputer/output/models/ppo_lstm_10d_best.zip
- DQN模型: /mnt/okcomputer/output/models/dqn_10d_000949.zip
- A2C模型: /mnt/okcomputer/output/models/a2c_10d_000949.zip

## 生成时间
2026-04-14 15:47:22
