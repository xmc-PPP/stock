# 监控与再训练Agent - 监控指标说明

## 一、系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                    监控与再训练Agent                              │
├─────────────────────────────────────────────────────────────────┤
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  │
│  │  性能监控模块    │  │  漂移检测模块    │  │  版本管理模块    │  │
│  │  (10日滚动)     │  │   (KL散度)      │  │  (保留3版本)     │  │
│  └────────┬────────┘  └────────┬────────┘  └────────┬────────┘  │
│           │                    │                    │           │
│           └────────────────────┼────────────────────┘           │
│                                ▼                                │
│                    ┌─────────────────┐                          │
│                    │  再训练触发管理器 │                          │
│                    │  (4种触发条件)   │                          │
│                    └────────┬────────┘                          │
│                             ▼                                   │
│                    ┌─────────────────┐                          │
│                    │   增量训练流程   │                          │
│                    │ (Warm Start)    │                          │
│                    └─────────────────┘                          │
└─────────────────────────────────────────────────────────────────┘
```

## 二、监控指标体系

### 2.1 10日滚动性能监控

| 指标名称 | 计算公式 | 阈值/目标 | 报警级别 |
|---------|---------|----------|---------|
| **夏普比率** | $Sharpe = \frac{\sqrt{252} \times (R_p - R_f)}{\sigma_p}$ | < 0.5 报警 | 🔴 高 |
| **最大回撤** | $MDD = \max_{t} \frac{Peak_t - Current_t}{Peak_t}$ | > 5% 报警 | 🔴 高 |
| **胜率** | $WinRate = \frac{盈利交易次数}{总交易次数}$ | 目标 > 55% | 🟡 中 |
| **盈亏比** | $PLR = \frac{平均盈利}{|平均亏损|}$ | 目标 > 1.5 | 🟡 中 |
| **累计收益** | $CR = \prod_{i=1}^{n}(1 + r_i) - 1$ | 监控 | 🟢 低 |

#### 夏普比率 (Sharpe Ratio)
- **定义**: 风险调整后的收益率
- **计算**: 日收益率年化均值 / 日收益率标准差 × √252
- **阈值**: < 0.5 触发报警
- **意义**: 衡量每单位风险获得的超额收益

#### 最大回撤 (Maximum Drawdown)
- **定义**: 从峰值到谷底的最大跌幅
- **计算**: (峰值 - 谷值) / 峰值
- **阈值**: > 5% 触发报警
- **意义**: 衡量策略的最坏情况损失

#### 胜率 (Win Rate)
- **定义**: 盈利交易占总交易的百分比
- **计算**: 盈利次数 / 总交易次数
- **目标**: > 55%
- **意义**: 衡量策略的稳定性

#### 盈亏比 (Profit/Loss Ratio)
- **定义**: 平均盈利与平均亏损的比率
- **计算**: 平均盈利 / |平均亏损|
- **目标**: > 1.5
- **意义**: 衡量风险收益比

### 2.2 数据漂移检测 (KL散度)

| 指标名称 | 计算公式 | 阈值 | 报警级别 |
|---------|---------|------|---------|
| **KL散度** | $D_{KL}(P||Q) = \sum P(x) \log\frac{P(x)}{Q(x)}$ | > 0.1 | 🔴 高 |

#### KL散度 (Kullback-Leibler Divergence)
- **定义**: 衡量两个概率分布之间的差异
- **计算**: 
  1. 对参考数据和当前数据分别计算直方图
  2. 归一化得到概率分布
  3. 计算KL散度
- **阈值**: > 0.1 触发数据更新
- **意义**: 检测特征分布是否发生显著变化

#### 漂移检测流程
```
1. 收集参考数据(训练集)的特征分布
2. 每日计算当前数据与参考数据的KL散度
3. 对每个特征单独计算KL散度
4. 如果任意特征KL > 0.1，标记为漂移特征
5. 触发再训练流程
```

## 三、再训练触发机制

### 3.1 触发条件 (满足任一即触发)

| 条件编号 | 触发条件 | 阈值 | 优先级 |
|---------|---------|------|-------|
| 1 | 测试集10日夏普连续3个周期 < 0.5 | Sharpe < 0.5 × 3 | P1 |
| 2 | 数据漂移检测阳性 | KL > 0.1 | P1 |
| 3 | 累计收益回撤 > 15% | Drawdown > 15% | P2 |
| 4 | 新数据积累 > 60个交易日 | Days > 60 | P3 |

### 3.2 触发记录结构

```json
{
  "trigger_id": "trigger_YYYYMMDD_HHMMSS",
  "trigger_date": "2025-01-02",
  "trigger_reason": "data_drift",
  "trigger_value": 19.74,
  "old_model_version": "v20250101_120000",
  "new_model_version": "v20250102_150000",
  "status": "completed",
  "created_at": "2026-04-14T15:34:28",
  "completed_at": "2026-04-14T15:35:45"
}
```

### 3.3 状态流转

```
┌─────────┐    ┌──────────┐    ┌───────────┐    ┌──────────┐
│ pending │───▶│ running  │───▶│ completed │    │ failed   │
└─────────┘    └──────────┘    └───────────┘    └──────────┘
                                    │
                                    ▼
                              ┌──────────┐
                              │ rollback │
                              │ (if needed)│
                              └──────────┘
```

## 四、增量训练流程

### 4.1 训练参数

| 参数名称 | 值 | 说明 |
|---------|-----|-----|
| 学习率 | 1e-4 | 比初始训练低10倍 |
| 训练轮数 | 5 | 快速fine-tune |
| 数据范围 | 最近1年 | 保持时效性 |
| 初始化 | Warm Start | 加载原模型参数 |

### 4.2 模型替换条件

```
新模型夏普 > 旧模型夏普 + 0.2  →  替换
新模型夏普 ≤ 旧模型夏普 + 0.2  →  保留旧模型，记录失败
```

### 4.3 训练流程图

```
┌──────────────────────────────────────────────────────────────┐
│                      增量训练流程                              │
├──────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐      │
│  │ 加载原模型   │───▶│ 加载最近1年 │───▶│ Fine-tune   │      │
│  │ (Warm Start)│    │ 数据        │    │ (lr=1e-4)   │      │
│  └─────────────┘    └─────────────┘    └──────┬──────┘      │
│                                                │              │
│                                                ▼              │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐      │
│  │ 模型替换    │◀───│ 验证条件    │◀───│ 验证集测试  │      │
│  │ (如果通过)  │    │ (Sharpe+0.2)│    │             │      │
│  └─────────────┘    └─────────────┘    └─────────────┘      │
│         │                                                     │
│         ▼                                                     │
│  ┌─────────────┐                                              │
│  │ 创建新版本  │                                              │
│  │ 清理旧版本  │                                              │
│  └─────────────┘                                              │
│                                                               │
└──────────────────────────────────────────────────────────────┘
```

## 五、模型版本管理

### 5.1 版本结构

```json
{
  "version_id": "v20260414_153434",
  "created_at": "2026-04-14T15:34:34",
  "sharpe_ratio": 1.0,
  "max_drawdown": 0.03,
  "win_rate": 0.58,
  "file_path": "/mnt/okcomputer/output/models/model_v20260414_153434.pkl",
  "is_active": true,
  "parent_version": "v20260414_153428"
}
```

### 5.2 版本保留策略

| 策略 | 说明 |
|-----|-----|
| 保留数量 | 最多3个版本 |
| 清理时机 | 创建新版本时自动清理 |
| 保留规则 | 保留最近3个版本 |
| 回滚支持 | 支持回滚到任意历史版本 |

### 5.3 回滚机制

```python
# 回滚到指定版本
agent.version_manager.rollback("v20260414_153428")

# 获取当前激活版本
active = agent.version_manager.get_active_version()

# 加载指定版本模型
model = agent.version_manager.load_model("v20260414_153428")
```

## 六、监控日志结构

### 6.1 日志文件

| 文件名称 | 说明 |
|---------|-----|
| `monitor_agent.log` | 运行日志 |
| `monitoring_log.json` | 详细监控记录 |
| `monitoring_report.json` | 监控报告摘要 |
| `retrain_triggers.json` | 再训练触发记录 |
| `version_history.json` | 模型版本历史 |

### 6.2 监控日志条目

```json
{
  "timestamp": "2026-04-14T15:34:28",
  "date": "2025-01-02",
  "metrics": {
    "sharpe_ratio": 0.45,
    "max_drawdown": -0.06,
    "win_rate": 0.52,
    "profit_loss_ratio": 1.3,
    "cumulative_return": 0.05
  },
  "alerts": [
    {
      "type": "sharpe_ratio_low",
      "value": 0.45,
      "threshold": 0.5,
      "message": "夏普比率 0.45 低于阈值 0.5"
    }
  ]
}
```

## 七、使用示例

### 7.1 初始化Agent

```python
from monitor_agent import MonitorAgent

# 初始化
agent = MonitorAgent(
    feature_file='/mnt/okcomputer/output/features_10d_000949.csv',
    model_dir='/mnt/okcomputer/output/models',
    output_dir='/mnt/okcomputer/output'
)

# 加载特征数据
df = agent.load_features()

# 设置参考数据
agent.set_reference_data(df)
```

### 7.2 运行监控周期

```python
# 运行单个监控周期
result = agent.run_monitoring_cycle(
    current_data=current_df,
    daily_returns=daily_returns_list
)

# 检查是否需要再训练
if result['trigger']:
    trigger = RetrainTrigger(**result['trigger'])
    agent.simulate_retrain(trigger)
```

### 7.3 生成监控报告

```python
# 生成完整报告
report = agent.generate_report()

# 打印关键指标
print(f"当前激活模型: {report['active_model']['version_id']}")
print(f"夏普比率: {report['active_model']['sharpe_ratio']}")
print(f"总触发次数: {report['retrain_summary']['total_triggers']}")
```

## 八、报警级别定义

| 级别 | 颜色 | 说明 | 响应时间 |
|-----|-----|-----|---------|
| 🔴 高 | 红色 | 需要立即处理 | 1小时内 |
| 🟡 中 | 黄色 | 需要关注 | 24小时内 |
| 🟢 低 | 绿色 | 信息提示 | 无需响应 |

## 九、配置文件

### 9.1 监控阈值配置

```python
@dataclass
class MonitoringThresholds:
    # 性能监控阈值
    sharpe_ratio_min: float = 0.5          # 夏普比率报警阈值
    max_drawdown_max: float = 0.05         # 最大回撤报警阈值 (5%)
    win_rate_target: float = 0.55          # 胜率目标
    profit_loss_ratio_target: float = 1.5  # 盈亏比目标
    
    # 数据漂移阈值
    kl_divergence_threshold: float = 0.1   # KL散度阈值
    
    # 再训练触发阈值
    cumulative_drawdown_max: float = 0.15  # 累计回撤阈值 (15%)
    new_data_threshold: int = 60           # 新数据积累阈值 (60个交易日)
    sharpe_low_consecutive: int = 3        # 夏普连续低值次数
```

## 十、输出文件清单

| 文件路径 | 说明 |
|---------|-----|
| `/mnt/okcomputer/output/monitor_agent.py` | 监控Agent主程序 |
| `/mnt/okcomputer/output/monitor_agent.log` | 运行日志 |
| `/mnt/okcomputer/output/monitoring_log.json` | 监控日志 |
| `/mnt/okcomputer/output/monitoring_report.json` | 监控报告 |
| `/mnt/okcomputer/output/retrain_triggers.json` | 再训练触发记录 |
| `/mnt/okcomputer/output/models/version_history.json` | 版本历史 |
| `/mnt/okcomputer/output/models/model_*.pkl` | 模型文件 |

---

**文档版本**: 1.0  
**生成时间**: 2026-04-14  
**作者**: 监控与再训练Agent
