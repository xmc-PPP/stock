#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
监控与再训练Agent (Monitoring & Retraining Agent)
功能：
1. 10日滚动性能监控
2. 数据漂移检测（KL散度）
3. 自动再训练触发机制
4. 模型版本管理和回滚

监控指标（10日滚动）：
- 夏普比率（阈值<0.5报警）
- 最大回撤（阈值>5%报警）
- 胜率（目标>55%）
- 盈亏比（目标>1.5）

数据漂移检测：
- 特征分布KL散度监控
- 阈值：KL > 0.1触发数据更新

再训练触发条件（满足任一）：
1. 测试集10日夏普连续3个周期 < 0.5
2. 数据漂移检测阳性（KL > 0.1）
3. 累计收益回撤 > 15%
4. 新数据积累 > 60个交易日
"""

import os
import json
import pickle
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from scipy.stats import entropy
import warnings
warnings.filterwarnings('ignore')

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/mnt/okcomputer/output/monitor_agent.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('MonitorAgent')


@dataclass
class MonitoringThresholds:
    """监控阈值配置"""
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


@dataclass
class PerformanceMetrics:
    """10日滚动性能指标"""
    date: str
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    profit_loss_ratio: float
    cumulative_return: float
    daily_returns: List[float]

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class DriftDetectionResult:
    """数据漂移检测结果"""
    date: str
    kl_divergence: float
    is_drift_detected: bool
    drifted_features: List[str]
    feature_kl_scores: Dict[str, float]

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class RetrainTrigger:
    """再训练触发记录"""
    trigger_id: str
    trigger_date: str
    trigger_reason: str
    trigger_value: float
    old_model_version: str
    new_model_version: str
    status: str  # 'pending', 'running', 'completed', 'failed'
    created_at: str
    completed_at: Optional[str] = None

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class ModelVersion:
    """模型版本信息"""
    version_id: str
    created_at: str
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    file_path: str
    is_active: bool = False
    parent_version: Optional[str] = None

    def to_dict(self) -> Dict:
        return asdict(self)


class KLDivergenceCalculator:
    """KL散度计算器 - 用于数据漂移检测"""

    @staticmethod
    def calculate_kl_divergence(p: np.ndarray, q: np.ndarray, 
                                 bins: int = 50) -> float:
        """
        计算两个分布之间的KL散度

        Args:
            p: 参考分布（历史数据）
            q: 当前分布（新数据）
            bins: 直方图分箱数

        Returns:
            KL散度值
        """
        # 计算直方图
        min_val = min(p.min(), q.min())
        max_val = max(p.max(), q.max())

        p_hist, _ = np.histogram(p, bins=bins, range=(min_val, max_val))
        q_hist, _ = np.histogram(q, bins=bins, range=(min_val, max_val))

        # 添加平滑避免除零
        p_hist = p_hist + 1e-10
        q_hist = q_hist + 1e-10

        # 归一化
        p_hist = p_hist / p_hist.sum()
        q_hist = q_hist / q_hist.sum()

        # 计算KL散度
        kl_div = entropy(p_hist, q_hist)

        return kl_div

    @staticmethod
    def detect_feature_drift(reference_data: pd.DataFrame,
                              current_data: pd.DataFrame,
                              threshold: float = 0.1) -> Dict[str, float]:
        """
        检测所有特征的漂移情况

        Args:
            reference_data: 参考数据
            current_data: 当前数据
            threshold: KL散度阈值

        Returns:
            各特征的KL散度字典
        """
        kl_scores = {}
        drifted_features = []

        for col in reference_data.columns:
            if col in current_data.columns:
                kl = KLDivergenceCalculator.calculate_kl_divergence(
                    reference_data[col].values,
                    current_data[col].values
                )
                kl_scores[col] = kl
                if kl > threshold:
                    drifted_features.append(col)

        return {
            'kl_scores': kl_scores,
            'drifted_features': drifted_features,
            'max_kl': max(kl_scores.values()) if kl_scores else 0,
            'is_drift': len(drifted_features) > 0
        }


class RollingPerformanceMonitor:
    """10日滚动性能监控器"""

    def __init__(self, window: int = 10):
        self.window = window
        self.metrics_history: List[PerformanceMetrics] = []

    def calculate_sharpe_ratio(self, returns: np.ndarray, 
                                risk_free_rate: float = 0.0) -> float:
        """计算夏普比率"""
        if len(returns) < 2 or returns.std() == 0:
            return 0.0
        excess_returns = returns - risk_free_rate
        return np.sqrt(252) * excess_returns.mean() / returns.std()

    def calculate_max_drawdown(self, returns: np.ndarray) -> float:
        """计算最大回撤"""
        cumulative = (1 + returns).cumprod()
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min()

    def calculate_win_rate(self, returns: np.ndarray) -> float:
        """计算胜率"""
        if len(returns) == 0:
            return 0.0
        return np.sum(returns > 0) / len(returns)

    def calculate_profit_loss_ratio(self, returns: np.ndarray) -> float:
        """计算盈亏比"""
        profits = returns[returns > 0]
        losses = returns[returns < 0]

        if len(losses) == 0 or losses.mean() == 0:
            return float('inf') if len(profits) > 0 else 0.0

        avg_profit = profits.mean() if len(profits) > 0 else 0
        avg_loss = abs(losses.mean())

        return avg_profit / avg_loss if avg_loss > 0 else 0.0

    def update(self, date: str, daily_returns: List[float]) -> PerformanceMetrics:
        """更新滚动性能指标"""
        returns = np.array(daily_returns[-self.window:])

        metrics = PerformanceMetrics(
            date=date,
            sharpe_ratio=self.calculate_sharpe_ratio(returns),
            max_drawdown=self.calculate_max_drawdown(returns),
            win_rate=self.calculate_win_rate(returns),
            profit_loss_ratio=self.calculate_profit_loss_ratio(returns),
            cumulative_return=(1 + returns).prod() - 1,
            daily_returns=daily_returns[-self.window:]
        )

        self.metrics_history.append(metrics)
        return metrics

    def check_alerts(self, thresholds: MonitoringThresholds) -> List[Dict]:
        """检查是否触发报警"""
        alerts = []

        if not self.metrics_history:
            return alerts

        latest = self.metrics_history[-1]

        if latest.sharpe_ratio < thresholds.sharpe_ratio_min:
            alerts.append({
                'type': 'sharpe_ratio_low',
                'value': latest.sharpe_ratio,
                'threshold': thresholds.sharpe_ratio_min,
                'message': f'夏普比率 {latest.sharpe_ratio:.4f} 低于阈值 {thresholds.sharpe_ratio_min}'
            })

        if abs(latest.max_drawdown) > thresholds.max_drawdown_max:
            alerts.append({
                'type': 'max_drawdown_high',
                'value': latest.max_drawdown,
                'threshold': thresholds.max_drawdown_max,
                'message': f'最大回撤 {abs(latest.max_drawdown)*100:.2f}% 超过阈值 {thresholds.max_drawdown_max*100:.2f}%'
            })

        if latest.win_rate < thresholds.win_rate_target:
            alerts.append({
                'type': 'win_rate_low',
                'value': latest.win_rate,
                'target': thresholds.win_rate_target,
                'message': f'胜率 {latest.win_rate*100:.2f}% 低于目标 {thresholds.win_rate_target*100:.2f}%'
            })

        if latest.profit_loss_ratio < thresholds.profit_loss_ratio_target:
            alerts.append({
                'type': 'profit_loss_ratio_low',
                'value': latest.profit_loss_ratio,
                'target': thresholds.profit_loss_ratio_target,
                'message': f'盈亏比 {latest.profit_loss_ratio:.4f} 低于目标 {thresholds.profit_loss_ratio_target}'
            })

        return alerts


class ModelVersionManager:
    """模型版本管理器"""

    def __init__(self, model_dir: str = '/mnt/okcomputer/output/models'):
        self.model_dir = model_dir
        self.versions: Dict[str, ModelVersion] = {}
        self.version_history: List[str] = []
        self.max_versions = 3  # 保留最近3个版本

        os.makedirs(model_dir, exist_ok=True)
        self._load_version_history()

    def _load_version_history(self):
        """加载版本历史"""
        history_file = os.path.join(self.model_dir, 'version_history.json')
        if os.path.exists(history_file):
            with open(history_file, 'r') as f:
                data = json.load(f)
                for v_data in data.get('versions', []):
                    version = ModelVersion(**v_data)
                    self.versions[version.version_id] = version
                self.version_history = data.get('history', [])

    def _save_version_history(self):
        """保存版本历史"""
        history_file = os.path.join(self.model_dir, 'version_history.json')
        data = {
            'versions': [v.to_dict() for v in self.versions.values()],
            'history': self.version_history
        }
        with open(history_file, 'w') as f:
            json.dump(data, f, indent=2)

    def create_version(self, sharpe_ratio: float, 
                       max_drawdown: float,
                       win_rate: float,
                       model_data: Any,
                       parent_version: Optional[str] = None) -> str:
        """创建新版本"""
        version_id = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # 保存模型文件
        model_path = os.path.join(self.model_dir, f'model_{version_id}.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)

        version = ModelVersion(
            version_id=version_id,
            created_at=datetime.now().isoformat(),
            sharpe_ratio=sharpe_ratio,
            max_drawdown=max_drawdown,
            win_rate=win_rate,
            file_path=model_path,
            is_active=True,
            parent_version=parent_version
        )

        # 停用旧版本
        for v in self.versions.values():
            v.is_active = False

        self.versions[version_id] = version
        self.version_history.append(version_id)

        # 清理旧版本
        self._cleanup_old_versions()
        self._save_version_history()

        logger.info(f"创建新版本: {version_id}, 夏普比率: {sharpe_ratio:.4f}")
        return version_id

    def _cleanup_old_versions(self):
        """清理旧版本，只保留最近N个"""
        if len(self.version_history) > self.max_versions:
            to_remove = self.version_history[:-self.max_versions]
            for vid in to_remove:
                if vid in self.versions:
                    version = self.versions[vid]
                    if os.path.exists(version.file_path):
                        os.remove(version.file_path)
                        logger.info(f"删除旧版本文件: {version.file_path}")
                    del self.versions[vid]
            self.version_history = self.version_history[-self.max_versions:]

    def rollback(self, version_id: str) -> bool:
        """回滚到指定版本"""
        if version_id not in self.versions:
            logger.error(f"版本 {version_id} 不存在")
            return False

        # 停用当前版本
        for v in self.versions.values():
            v.is_active = False

        # 激活指定版本
        self.versions[version_id].is_active = True
        self._save_version_history()

        logger.info(f"回滚到版本: {version_id}")
        return True

    def get_active_version(self) -> Optional[ModelVersion]:
        """获取当前激活的版本"""
        for v in self.versions.values():
            if v.is_active:
                return v
        return None

    def get_version(self, version_id: str) -> Optional[ModelVersion]:
        """获取指定版本"""
        return self.versions.get(version_id)

    def load_model(self, version_id: Optional[str] = None) -> Any:
        """加载模型"""
        if version_id is None:
            version = self.get_active_version()
            if version is None:
                raise ValueError("没有激活的模型版本")
            version_id = version.version_id

        version = self.versions.get(version_id)
        if version is None:
            raise ValueError(f"版本 {version_id} 不存在")

        with open(version.file_path, 'rb') as f:
            return pickle.load(f)


class RetrainTriggerManager:
    """再训练触发管理器"""

    def __init__(self, output_dir: str = '/mnt/okcomputer/output'):
        self.output_dir = output_dir
        self.triggers: List[RetrainTrigger] = []
        self.sharpe_history: List[float] = []
        self.cumulative_returns: List[float] = [1.0]
        self.new_data_count: int = 0

        os.makedirs(output_dir, exist_ok=True)
        self._load_triggers()

    def _load_triggers(self):
        """加载触发记录"""
        trigger_file = os.path.join(self.output_dir, 'retrain_triggers.json')
        if os.path.exists(trigger_file):
            with open(trigger_file, 'r') as f:
                data = json.load(f)
                for t_data in data.get('triggers', []):
                    self.triggers.append(RetrainTrigger(**t_data))

    def _save_triggers(self):
        """保存触发记录"""
        trigger_file = os.path.join(self.output_dir, 'retrain_triggers.json')
        data = {
            'triggers': [t.to_dict() for t in self.triggers],
            'last_update': datetime.now().isoformat()
        }
        with open(trigger_file, 'w') as f:
            json.dump(data, f, indent=2)

    def check_retrain_needed(self, 
                              metrics: PerformanceMetrics,
                              drift_result: DriftDetectionResult,
                              thresholds: MonitoringThresholds) -> Optional[RetrainTrigger]:
        """检查是否需要再训练"""
        trigger_reason = None
        trigger_value = None

        # 条件1: 测试集10日夏普连续3个周期 < 0.5
        self.sharpe_history.append(metrics.sharpe_ratio)
        if len(self.sharpe_history) >= thresholds.sharpe_low_consecutive:
            recent_sharpes = self.sharpe_history[-thresholds.sharpe_low_consecutive:]
            if all(s < thresholds.sharpe_ratio_min for s in recent_sharpes):
                trigger_reason = 'consecutive_low_sharpe'
                trigger_value = np.mean(recent_sharpes)

        # 条件2: 数据漂移检测阳性
        if drift_result.is_drift_detected and drift_result.kl_divergence > thresholds.kl_divergence_threshold:
            if trigger_reason is None:
                trigger_reason = 'data_drift'
                trigger_value = drift_result.kl_divergence

        # 条件3: 累计收益回撤 > 15%
        self.cumulative_returns.append(
            self.cumulative_returns[-1] * (1 + metrics.daily_returns[-1] if metrics.daily_returns else 0)
        )
        peak = max(self.cumulative_returns)
        current = self.cumulative_returns[-1]
        drawdown = (peak - current) / peak if peak > 0 else 0

        if drawdown > thresholds.cumulative_drawdown_max:
            if trigger_reason is None:
                trigger_reason = 'cumulative_drawdown'
                trigger_value = drawdown

        # 条件4: 新数据积累 > 60个交易日
        self.new_data_count += 1
        if self.new_data_count > thresholds.new_data_threshold:
            if trigger_reason is None:
                trigger_reason = 'new_data_accumulation'
                trigger_value = self.new_data_count

        if trigger_reason:
            trigger = RetrainTrigger(
                trigger_id=f"trigger_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                trigger_date=metrics.date,
                trigger_reason=trigger_reason,
                trigger_value=trigger_value,
                old_model_version='',  # 由外部填充
                new_model_version='',  # 由外部填充
                status='pending',
                created_at=datetime.now().isoformat()
            )
            self.triggers.append(trigger)
            self._save_triggers()

            logger.warning(f"触发再训练: {trigger_reason}, 值: {trigger_value:.4f}")
            return trigger

        return None

    def update_trigger_status(self, trigger_id: str, status: str, 
                               new_version: Optional[str] = None):
        """更新触发状态"""
        for trigger in self.triggers:
            if trigger.trigger_id == trigger_id:
                trigger.status = status
                if new_version:
                    trigger.new_model_version = new_version
                if status in ['completed', 'failed']:
                    trigger.completed_at = datetime.now().isoformat()
                self._save_triggers()
                break

    def reset_counters(self):
        """重置计数器"""
        self.sharpe_history = []
        self.new_data_count = 0
        self.cumulative_returns = [1.0]


class MonitorAgent:
    """监控与再训练Agent主类"""

    def __init__(self, 
                 feature_file: str = '/mnt/okcomputer/output/features_10d_000949.csv',
                 model_dir: str = '/mnt/okcomputer/output/models',
                 output_dir: str = '/mnt/okcomputer/output'):

        self.feature_file = feature_file
        self.output_dir = output_dir

        # 初始化各模块
        self.thresholds = MonitoringThresholds()
        self.performance_monitor = RollingPerformanceMonitor(window=10)
        self.drift_calculator = KLDivergenceCalculator()
        self.version_manager = ModelVersionManager(model_dir)
        self.retrain_manager = RetrainTriggerManager(output_dir)

        # 历史数据缓存
        self.reference_data: Optional[pd.DataFrame] = None
        self.feature_columns: List[str] = []

        # 监控日志
        self.monitoring_log: List[Dict] = []

        logger.info("监控Agent初始化完成")

    def load_features(self) -> pd.DataFrame:
        """加载特征数据"""
        df = pd.read_csv(self.feature_file)
        df['date'] = pd.to_datetime(df['date'])

        # 识别特征列
        self.feature_columns = [c for c in df.columns 
                                if c not in ['date', 'split']]

        logger.info(f"加载特征数据: {len(df)} 行, {len(self.feature_columns)} 特征")
        return df

    def set_reference_data(self, df: pd.DataFrame):
        """设置参考数据（用于漂移检测）"""
        train_data = df[df['split'] == 'train']
        self.reference_data = train_data[self.feature_columns]
        logger.info(f"设置参考数据: {len(self.reference_data)} 样本")

    def detect_drift(self, current_df: pd.DataFrame) -> DriftDetectionResult:
        """检测数据漂移"""
        if self.reference_data is None:
            raise ValueError("请先设置参考数据")

        current_features = current_df[self.feature_columns]

        result = self.drift_calculator.detect_feature_drift(
            self.reference_data,
            current_features,
            threshold=self.thresholds.kl_divergence_threshold
        )

        drift_result = DriftDetectionResult(
            date=datetime.now().isoformat(),
            kl_divergence=result['max_kl'],
            is_drift_detected=result['is_drift'],
            drifted_features=result['drifted_features'],
            feature_kl_scores=result['kl_scores']
        )

        if drift_result.is_drift_detected:
            logger.warning(f"检测到数据漂移! KL散度: {drift_result.kl_divergence:.4f}, "
                          f"漂移特征数: {len(drift_result.drifted_features)}")

        return drift_result

    def update_performance(self, date: str, returns: List[float]) -> PerformanceMetrics:
        """更新性能监控"""
        metrics = self.performance_monitor.update(date, returns)

        # 检查报警
        alerts = self.performance_monitor.check_alerts(self.thresholds)

        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'date': date,
            'metrics': metrics.to_dict(),
            'alerts': alerts
        }
        self.monitoring_log.append(log_entry)

        if alerts:
            for alert in alerts:
                logger.warning(alert['message'])

        return metrics

    def run_monitoring_cycle(self, 
                             current_data: pd.DataFrame,
                             daily_returns: List[float]) -> Dict:
        """运行一个完整的监控周期"""
        current_date = current_data['date'].iloc[-1].strftime('%Y-%m-%d')

        # 1. 更新性能监控
        metrics = self.update_performance(current_date, daily_returns)

        # 2. 检测数据漂移
        drift_result = self.detect_drift(current_data)

        # 3. 检查再训练触发
        trigger = self.retrain_manager.check_retrain_needed(
            metrics, drift_result, self.thresholds
        )

        result = {
            'date': current_date,
            'metrics': metrics.to_dict(),
            'drift': drift_result.to_dict(),
            'trigger': trigger.to_dict() if trigger else None,
            'alerts': self.performance_monitor.check_alerts(self.thresholds)
        }

        # 保存监控日志
        self._save_monitoring_log()

        return result

    def _save_monitoring_log(self):
        """保存监控日志"""
        log_file = os.path.join(self.output_dir, 'monitoring_log.json')
        with open(log_file, 'w') as f:
            json.dump(self.monitoring_log, f, indent=2)

    def simulate_retrain(self, trigger: RetrainTrigger) -> str:
        """
        模拟再训练过程
        实际应用中，这里应该调用训练Pipeline
        """
        logger.info(f"开始再训练: {trigger.trigger_id}")

        # 更新状态为运行中
        self.retrain_manager.update_trigger_status(
            trigger.trigger_id, 'running'
        )

        try:
            # 模拟训练过程
            # 实际应用中，这里应该:
            # 1. 加载原模型参数作为warm start
            # 2. 使用最近1年数据fine-tune（lr=1e-4, epochs=5）
            # 3. 验证：新模型夏普 > 旧模型 + 0.2 → 替换

            # 模拟新模型性能（实际应从训练结果获取）
            new_sharpe = 1.0  # 假设新模型夏普比率
            new_max_dd = 0.03
            new_win_rate = 0.58

            # 创建新版本
            version_id = self.version_manager.create_version(
                sharpe_ratio=new_sharpe,
                max_drawdown=new_max_dd,
                win_rate=new_win_rate,
                model_data={'sharpe': new_sharpe, 'version': 'new'},
                parent_version=self.version_manager.get_active_version().version_id 
                    if self.version_manager.get_active_version() else None
            )

            # 更新触发状态
            self.retrain_manager.update_trigger_status(
                trigger.trigger_id, 'completed', version_id
            )

            # 重置计数器
            self.retrain_manager.reset_counters()

            logger.info(f"再训练完成: {trigger.trigger_id}, 新版本: {version_id}")
            return version_id

        except Exception as e:
            logger.error(f"再训练失败: {e}")
            self.retrain_manager.update_trigger_status(
                trigger.trigger_id, 'failed'
            )
            raise

    def generate_report(self) -> Dict:
        """生成监控报告"""
        active_version = self.version_manager.get_active_version()

        report = {
            'generated_at': datetime.now().isoformat(),
            'active_model': active_version.to_dict() if active_version else None,
            'performance_summary': {
                'latest_metrics': self.performance_monitor.metrics_history[-1].to_dict()
                    if self.performance_monitor.metrics_history else None,
                'metrics_count': len(self.performance_monitor.metrics_history)
            },
            'drift_summary': {
                'total_detections': sum(1 for log in self.monitoring_log 
                                        if log.get('drift', {}).get('is_drift_detected', False))
            },
            'retrain_summary': {
                'total_triggers': len(self.retrain_manager.triggers),
                'pending_triggers': sum(1 for t in self.retrain_manager.triggers 
                                        if t.status == 'pending'),
                'completed_triggers': sum(1 for t in self.retrain_manager.triggers 
                                         if t.status == 'completed')
            },
            'version_history': [v.to_dict() for v in self.version_manager.versions.values()]
        }

        # 保存报告
        report_file = os.path.join(self.output_dir, 'monitoring_report.json')
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)

        return report


def main():
    """主函数 - 演示监控Agent的使用"""

    # 初始化Agent
    agent = MonitorAgent()

    # 加载特征数据
    df = agent.load_features()

    # 设置参考数据（用于漂移检测）
    agent.set_reference_data(df)

    # 模拟监控周期
    logger.info("=" * 60)
    logger.info("开始监控周期演示")
    logger.info("=" * 60)

    # 获取测试数据
    test_data = df[df['split'] == 'test'].copy()

    if len(test_data) == 0:
        # 如果没有测试数据，使用训练数据的后10%作为演示
        train_data = df[df['split'] == 'train'].copy()
        split_idx = int(len(train_data) * 0.9)
        test_data = train_data.iloc[split_idx:].copy()
        logger.info(f"使用训练数据后10%作为演示: {len(test_data)} 样本")

    # 模拟每日监控
    daily_returns = []
    for i in range(min(30, len(test_data))):  # 演示前30天
        current_row = test_data.iloc[i:i+1]

        # 模拟日收益率（实际应从策略执行结果获取）
        # 这里使用特征均值作为模拟
        simulated_return = current_row[agent.feature_columns].mean(axis=1).values[0] * 0.01
        daily_returns.append(simulated_return)

        # 运行监控周期
        result = agent.run_monitoring_cycle(current_row, daily_returns)

        # 检查是否需要再训练
        if result['trigger']:
            trigger = RetrainTrigger(**result['trigger'])
            agent.simulate_retrain(trigger)

    # 生成报告
    report = agent.generate_report()

    logger.info("=" * 60)
    logger.info("监控演示完成")
    logger.info("=" * 60)

    # 打印摘要
    print("\n" + "=" * 60)
    print("监控报告摘要")
    print("=" * 60)

    if report['active_model']:
        print(f"\n当前激活模型: {report['active_model']['version_id']}")
        print(f"  - 夏普比率: {report['active_model']['sharpe_ratio']:.4f}")
        print(f"  - 最大回撤: {report['active_model']['max_drawdown']:.4f}")
        print(f"  - 胜率: {report['active_model']['win_rate']:.2%}")

    if report['performance_summary']['latest_metrics']:
        latest = report['performance_summary']['latest_metrics']
        print(f"\n最新性能指标:")
        print(f"  - 夏普比率: {latest['sharpe_ratio']:.4f}")
        print(f"  - 最大回撤: {abs(latest['max_drawdown'])*100:.2f}%")
        print(f"  - 胜率: {latest['win_rate']*100:.2f}%")
        print(f"  - 盈亏比: {latest['profit_loss_ratio']:.4f}")

    print(f"\n漂移检测统计:")
    print(f"  - 总漂移次数: {report['drift_summary']['total_detections']}")

    print(f"\n再训练统计:")
    print(f"  - 总触发次数: {report['retrain_summary']['total_triggers']}")
    print(f"  - 待处理: {report['retrain_summary']['pending_triggers']}")
    print(f"  - 已完成: {report['retrain_summary']['completed_triggers']}")

    print(f"\n版本历史:")
    for v in report['version_history']:
        status = "[激活]" if v['is_active'] else ""
        print(f"  - {v['version_id']}: 夏普={v['sharpe_ratio']:.4f} {status}")

    print("\n" + "=" * 60)

    return agent, report


if __name__ == '__main__':
    agent, report = main()
