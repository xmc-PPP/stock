"""
风控检查模块 (Risk Check Module)
实现完整的风控硬约束和动态风控规则
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import json
from datetime import datetime, timedelta


class RiskLevel(Enum):
    """风险等级"""
    SAFE = "safe"           # 安全，可以交易
    WARNING = "warning"     # 警告，谨慎交易
    DANGER = "danger"       # 危险，禁止新开仓
    CRITICAL = "critical"   # 严重，强制减仓


@dataclass
class RiskCheckResult:
    """风控检查结果"""
    passed: bool                    # 是否通过风控
    risk_level: RiskLevel           # 风险等级
    reject_reasons: List[str]       # 拒绝原因列表
    warnings: List[str]             # 警告列表
    position_limit: float           # 仓位上限 (0-1)
    confidence_threshold: float     # 置信度阈值
    atr_limit: float                # ATR限制后的仓位上限


class RiskManager:
    """
    风险管理器
    实现风控硬约束和动态风控
    """
    
    # 风控硬约束阈值
    HARD_CONSTRAINTS = {
        'max_daily_drawdown': 0.03,          # 当日回撤 > 3%
        'max_10d_drawdown': 0.05,            # 连续10日回撤 > 5%
        'min_model_confidence': 0.60,        # 模型置信度 < 60%
        'max_trades_10d': 3,                 # 10日内交易次数 ≥ 3次
        'min_position_change': 0.05,         # 目标仓位与当前仓位差 < 5%
    }
    
    # 动态风控阈值
    DYNAMIC_CONSTRAINTS = {
        'atr_volatility_threshold': 0.05,    # 10日ATR > 5%时触发
        'atr_position_limit': 0.70,          # ATR触发时仓位上限70%
        'pe_valuation_threshold': 80,        # PE > 80倍时禁止新开仓
    }
    
    def __init__(self, 
                 initial_capital: float = 100000.0,
                 trade_history_file: str = None):
        """
        初始化风险管理器
        
        Args:
            initial_capital: 初始资金
            trade_history_file: 交易历史文件路径
        """
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.peak_capital = initial_capital
        
        # 交易历史
        self.trade_history: List[Dict] = []
        self.daily_pnl: List[Dict] = []
        
        # 加载交易历史
        if trade_history_file:
            self._load_trade_history(trade_history_file)
    
    def _load_trade_history(self, file_path: str):
        """加载交易历史"""
        try:
            df = pd.read_csv(file_path)
            self.trade_history = df.to_dict('records')
        except FileNotFoundError:
            self.trade_history = []
    
    def calculate_atr(self, df: pd.DataFrame, period: int = 10) -> float:
        """
        计算ATR (Average True Range)
        
        Args:
            df: 行情数据DataFrame
            period: ATR周期
            
        Returns:
            ATR值
        """
        high = df['最高价']
        low = df['最低价']
        close = df['收盘价']
        
        # 计算True Range
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean().iloc[-1]
        
        # 转换为百分比
        current_price = close.iloc[-1]
        atr_pct = atr / current_price if current_price > 0 else 0
        
        return atr_pct
    
    def calculate_drawdown(self, equity_curve: pd.Series) -> Tuple[float, float]:
        """
        计算回撤
        
        Args:
            equity_curve: 权益曲线
            
        Returns:
            (当日回撤, 最大回撤)
        """
        # 计算累计最大值
        running_max = equity_curve.expanding().max()
        
        # 计算回撤
        drawdown = (equity_curve - running_max) / running_max
        
        # 当日回撤
        daily_drawdown = drawdown.iloc[-1] if len(drawdown) > 0 else 0
        
        # 最大回撤
        max_drawdown = drawdown.min() if len(drawdown) > 0 else 0
        
        return daily_drawdown, max_drawdown
    
    def check_hard_constraints(self,
                               daily_drawdown: float,
                               drawdown_10d: float,
                               model_confidence: float,
                               trades_10d: int,
                               position_diff: float,
                               current_position: float,
                               target_position: float) -> List[str]:
        """
        检查风控硬约束
        
        Args:
            daily_drawdown: 当日回撤
            drawdown_10d: 10日回撤
            model_confidence: 模型置信度
            trades_10d: 10日内交易次数
            position_diff: 仓位变化幅度
            current_position: 当前仓位
            target_position: 目标仓位
            
        Returns:
            违反的约束列表
        """
        violations = []
        hc = self.HARD_CONSTRAINTS
        
        # 1. 当日回撤 > 3%
        if daily_drawdown < -hc['max_daily_drawdown']:
            violations.append(
                f"当日回撤 {daily_drawdown*100:.2f}% 超过阈值 {hc['max_daily_drawdown']*100:.1f}%"
            )
        
        # 2. 连续10日回撤 > 5%
        if drawdown_10d < -hc['max_10d_drawdown']:
            violations.append(
                f"10日回撤 {drawdown_10d*100:.2f}% 超过阈值 {hc['max_10d_drawdown']*100:.1f}%"
            )
        
        # 3. 模型置信度 < 60%
        if model_confidence < hc['min_model_confidence']:
            violations.append(
                f"模型置信度 {model_confidence*100:.1f}% 低于阈值 {hc['min_model_confidence']*100:.0f}%"
            )
        
        # 4. 10日内交易次数 ≥ 3次
        if trades_10d >= hc['max_trades_10d']:
            violations.append(
                f"10日内交易次数 {trades_10d} 超过阈值 {hc['max_trades_10d']}次"
            )
        
        # 5. 目标仓位与当前仓位差 < 5%
        if abs(position_diff) < hc['min_position_change']:
            violations.append(
                f"仓位变化 {abs(position_diff)*100:.2f}% 小于最小阈值 {hc['min_position_change']*100:.0f}%"
            )
        
        return violations
    
    def check_dynamic_constraints(self,
                                  atr_10d: float,
                                  pe_ratio: float,
                                  current_position: float,
                                  target_position: float) -> Tuple[List[str], float]:
        """
        检查动态风控约束
        
        Args:
            atr_10d: 10日ATR
            pe_ratio: 当前市盈率
            current_position: 当前仓位
            target_position: 目标仓位
            
        Returns:
            (警告列表, 调整后的仓位上限)
        """
        warnings = []
        dc = self.DYNAMIC_CONSTRAINTS
        position_limit = 1.0
        
        # 1. 波动率自适应：10日ATR > 5%时，仓位上限降至70%
        if atr_10d > dc['atr_volatility_threshold']:
            position_limit = dc['atr_position_limit']
            warnings.append(
                f"10日ATR {atr_10d*100:.2f}% > {dc['atr_volatility_threshold']*100:.0f}%，"
                f"仓位上限调整至 {dc['atr_position_limit']*100:.0f}%"
            )
        
        # 2. 估值保护：PE > 80倍时，禁止新开仓（仅允许减仓）
        if pe_ratio > dc['pe_valuation_threshold']:
            if target_position > current_position:
                warnings.append(
                    f"PE {pe_ratio:.1f} > {dc['pe_valuation_threshold']}倍，"
                    f"禁止新开仓，仅允许减仓"
                )
                # 限制目标仓位不超过当前仓位
                target_position = min(target_position, current_position)
        
        return warnings, position_limit
    
    def check_risk(self,
                   df_15d: pd.DataFrame,
                   model_confidence: float,
                   current_position: float,
                   target_position: float,
                   trade_date: str = None) -> RiskCheckResult:
        """
        执行完整风控检查
        
        Args:
            df_15d: 最近15日行情数据
            model_confidence: 模型置信度
            current_position: 当前仓位 (0-1)
            target_position: 目标仓位 (0-1)
            trade_date: 交易日期
            
        Returns:
            RiskCheckResult: 风控检查结果
        """
        reject_reasons = []
        warnings = []
        
        # 1. 计算关键指标
        # ATR
        atr_10d = self.calculate_atr(df_15d, period=10)
        
        # PE
        pe_ratio = df_15d['滚动市盈率'].iloc[-1] if '滚动市盈率' in df_15d.columns else 0
        
        # 回撤计算（使用收盘价模拟权益曲线）
        close_prices = df_15d['收盘价']
        daily_drawdown, max_drawdown = self.calculate_drawdown(close_prices)
        
        # 10日回撤
        if len(close_prices) >= 10:
            equity_10d = close_prices.iloc[-10:]
            _, drawdown_10d = self.calculate_drawdown(equity_10d)
        else:
            drawdown_10d = daily_drawdown
        
        # 10日内交易次数
        trades_10d = len([t for t in self.trade_history 
                         if (trade_date and 
                             (datetime.strptime(trade_date, '%Y-%m-%d') - 
                              datetime.strptime(t['date'], '%Y-%m-%d')).days <= 10)])
        
        # 仓位变化
        position_diff = target_position - current_position
        
        # 2. 检查硬约束
        hard_violations = self.check_hard_constraints(
            daily_drawdown=daily_drawdown,
            drawdown_10d=drawdown_10d,
            model_confidence=model_confidence,
            trades_10d=trades_10d,
            position_diff=position_diff,
            current_position=current_position,
            target_position=target_position
        )
        reject_reasons.extend(hard_violations)
        
        # 3. 检查动态约束
        dynamic_warnings, atr_limit = self.check_dynamic_constraints(
            atr_10d=atr_10d,
            pe_ratio=pe_ratio,
            current_position=current_position,
            target_position=target_position
        )
        warnings.extend(dynamic_warnings)
        
        # 4. 确定风险等级和仓位限制
        if len(reject_reasons) > 0:
            risk_level = RiskLevel.CRITICAL if daily_drawdown < -0.05 else RiskLevel.DANGER
            position_limit = 0.0
        elif len(warnings) > 0:
            risk_level = RiskLevel.WARNING
            position_limit = atr_limit
        else:
            risk_level = RiskLevel.SAFE
            position_limit = 1.0
        
        # 5. 应用仓位限制
        if target_position > position_limit:
            warnings.append(f"目标仓位 {target_position*100:.1f}% 超过限制 {position_limit*100:.1f}%，已调整")
            target_position = position_limit
        
        return RiskCheckResult(
            passed=len(reject_reasons) == 0,
            risk_level=risk_level,
            reject_reasons=reject_reasons,
            warnings=warnings,
            position_limit=position_limit,
            confidence_threshold=self.HARD_CONSTRAINTS['min_model_confidence'],
            atr_limit=atr_limit
        )
    
    def record_trade(self, 
                     date: str, 
                     action: str, 
                     position_before: float,
                     position_after: float,
                     price: float,
                     confidence: float):
        """
        记录交易
        
        Args:
            date: 交易日期
            action: 交易动作 (buy/sell/hold)
            position_before: 交易前仓位
            position_after: 交易后仓位
            price: 交易价格
            confidence: 模型置信度
        """
        trade = {
            'date': date,
            'action': action,
            'position_before': position_before,
            'position_after': position_after,
            'price': price,
            'confidence': confidence
        }
        self.trade_history.append(trade)
    
    def save_trade_history(self, file_path: str):
        """保存交易历史到CSV"""
        if self.trade_history:
            df = pd.DataFrame(self.trade_history)
            df.to_csv(file_path, index=False)
    
    def get_risk_summary(self) -> Dict:
        """获取风险摘要"""
        return {
            'total_trades': len(self.trade_history),
            'hard_constraints': self.HARD_CONSTRAINTS,
            'dynamic_constraints': self.DYNAMIC_CONSTRAINTS,
            'current_capital': self.current_capital,
            'peak_capital': self.peak_capital
        }


def create_risk_report(result: RiskCheckResult, 
                       stock_code: str,
                       trade_date: str) -> str:
    """
    生成风控报告
    
    Args:
        result: 风控检查结果
        stock_code: 股票代码
        trade_date: 交易日期
        
    Returns:
        风控报告字符串
    """
    report = []
    report.append("=" * 60)
    report.append(f"风控检查报告 - {stock_code} - {trade_date}")
    report.append("=" * 60)
    report.append(f"检查结果: {'通过' if result.passed else '未通过'}")
    report.append(f"风险等级: {result.risk_level.value}")
    report.append(f"仓位上限: {result.position_limit*100:.1f}%")
    report.append("")
    
    if result.reject_reasons:
        report.append("【拒绝原因】")
        for reason in result.reject_reasons:
            report.append(f"  - {reason}")
        report.append("")
    
    if result.warnings:
        report.append("【警告信息】")
        for warning in result.warnings:
            report.append(f"  - {warning}")
        report.append("")
    
    report.append("=" * 60)
    
    return "\n".join(report)


# 测试代码
if __name__ == "__main__":
    # 创建测试数据
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=15, freq='D')
    
    test_df = pd.DataFrame({
        '交易所行情日期': dates.strftime('%Y-%m-%d'),
        '最高价': 10 + np.random.randn(15).cumsum() * 0.5,
        '最低价': 9 + np.random.randn(15).cumsum() * 0.5,
        '收盘价': 9.5 + np.random.randn(15).cumsum() * 0.5,
        '滚动市盈率': [25.0] * 15
    })
    
    # 初始化风控管理器
    risk_manager = RiskManager()
    
    # 执行风控检查
    result = risk_manager.check_risk(
        df_15d=test_df,
        model_confidence=0.75,
        current_position=0.3,
        target_position=0.5,
        trade_date='2024-01-15'
    )
    
    # 生成报告
    report = create_risk_report(result, '000949', '2024-01-15')
    print(report)
