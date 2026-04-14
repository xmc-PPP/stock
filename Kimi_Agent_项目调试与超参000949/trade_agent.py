"""
实时交易Agent (Real-time Trading Agent)
实现每日收盘后的实时推理流程
"""

import numpy as np
import pandas as pd
import pickle
import json
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 导入风控模块
from risk_check import RiskManager, RiskCheckResult, create_risk_report, RiskLevel


@dataclass
class TradeSignal:
    """交易信号"""
    date: str                       # 交易日期
    stock_code: str                 # 股票代码
    action: str                     # 交易动作 (buy/sell/hold)
    target_position: float          # 目标仓位 (0-1)
    current_position: float         # 当前仓位
    confidence: float               # 模型置信度
    stop_loss_price: float          # 止损价格
    risk_result: RiskCheckResult    # 风控结果
    features: np.ndarray            # 使用的特征


@dataclass
class TradeInstruction:
    """交易指令"""
    date: str                       # 交易日期
    stock_code: str                 # 股票代码
    action: str                     # 交易动作
    shares: int                     # 交易股数
    target_position: float          # 目标仓位
    stop_loss_price: float          # 止损价格
    confidence: float               # 置信度评分
    reason: str                     # 交易理由


class FeatureEngineer:
    """特征工程 - 生成18维特征"""
    
    def __init__(self, scaler_params: Dict):
        """
        初始化特征工程
        
        Args:
            scaler_params: Scaler参数，包含mean和scale
        """
        self.scaler_mean = np.array(scaler_params['mean'])
        self.scaler_scale = np.array(scaler_params['scale'])
        
        # 18维特征名称
        self.feature_names = [
            'return_10d', 'return_5d', 'return_3d', 'return_1d',
            'rsi_10', 'macd_fast', 'bb_position', 'volatility_10d',
            'volume_ratio', 'turnover_spike', 'cmf_10',
            'pe_change_10d', 'pb_change_10d',
            'position_ratio', 'cash_ratio', 'drawdown_10d', 'sharpe_10d',
            'market_regime'
        ]
    
    def calculate_rsi(self, prices: pd.Series, period: int = 10) -> float:
        """计算RSI"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / (loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        return rsi.iloc[-1] / 100 - 0.5  # 归一化到[-0.5, 0.5]
    
    def calculate_macd(self, prices: pd.Series, fast: int = 12, slow: int = 26) -> float:
        """计算MACD"""
        ema_fast = prices.ewm(span=fast).mean()
        ema_slow = prices.ewm(span=slow).mean()
        macd = ema_fast - ema_slow
        # 归一化
        return macd.iloc[-1] / prices.iloc[-1] if prices.iloc[-1] > 0 else 0
    
    def calculate_bb_position(self, prices: pd.Series, period: int = 20) -> float:
        """计算布林带位置"""
        sma = prices.rolling(window=period).mean()
        std = prices.rolling(window=period).std()
        upper = sma + 2 * std
        lower = sma - 2 * std
        
        if upper.iloc[-1] != lower.iloc[-1]:
            position = (prices.iloc[-1] - lower.iloc[-1]) / (upper.iloc[-1] - lower.iloc[-1])
            return position - 0.5  # 归一化到[-0.5, 0.5]
        return 0
    
    def calculate_volatility(self, prices: pd.Series, period: int = 10) -> float:
        """计算波动率"""
        returns = prices.pct_change().dropna()
        volatility = returns.rolling(window=period).std()
        return volatility.iloc[-1] * np.sqrt(252)  # 年化波动率
    
    def calculate_cmf(self, df: pd.DataFrame, period: int = 10) -> float:
        """计算Chaikin Money Flow"""
        high = df['最高价']
        low = df['最低价']
        close = df['收盘价']
        volume = df['成交量']
        
        mfv = ((close - low) - (high - close)) / (high - low + 1e-10) * volume
        cmf = mfv.rolling(window=period).sum() / volume.rolling(window=period).sum()
        return cmf.iloc[-1]
    
    def generate_features(self, df: pd.DataFrame, 
                          current_position: float = 0.0,
                          historical_means: np.ndarray = None) -> np.ndarray:
        """
        生成18维特征
        
        Args:
            df: 行情数据DataFrame
            current_position: 当前仓位
            historical_means: 历史均值（用于冷启动填充）
            
        Returns:
            18维特征向量
        """
        close = df['收盘价']
        volume = df['成交量']
        
        features = []
        
        # 1-4. 收益率特征
        returns_10d = (close.iloc[-1] - close.iloc[-10]) / close.iloc[-10] if len(close) >= 10 else 0
        returns_5d = (close.iloc[-1] - close.iloc[-5]) / close.iloc[-5] if len(close) >= 5 else 0
        returns_3d = (close.iloc[-1] - close.iloc[-3]) / close.iloc[-3] if len(close) >= 3 else 0
        returns_1d = close.pct_change().iloc[-1] if len(close) >= 2 else 0
        
        features.extend([returns_10d, returns_5d, returns_3d, returns_1d])
        
        # 5-8. 技术指标
        rsi = self.calculate_rsi(close, 10) if len(close) >= 10 else 0
        macd = self.calculate_macd(close) if len(close) >= 26 else 0
        bb_pos = self.calculate_bb_position(close, 20) if len(close) >= 20 else 0
        volatility = self.calculate_volatility(close, 10) if len(close) >= 10 else 0
        
        features.extend([rsi, macd, bb_pos, volatility])
        
        # 9-11. 量价特征
        volume_ratio = volume.iloc[-1] / volume.iloc[-10:].mean() if len(volume) >= 10 else 1
        turnover_spike = 0  # 需要换手率数据
        cmf = self.calculate_cmf(df, 10) if len(df) >= 10 else 0
        
        features.extend([volume_ratio - 1, turnover_spike, cmf])
        
        # 12-13. 估值变化
        pe_change = 0
        pb_change = 0
        if '滚动市盈率' in df.columns and len(df) >= 10:
            pe_change = (df['滚动市盈率'].iloc[-1] - df['滚动市盈率'].iloc[-10]) / df['滚动市盈率'].iloc[-10]
        if '市净率' in df.columns and len(df) >= 10:
            pb_change = (df['市净率'].iloc[-1] - df['市净率'].iloc[-10]) / df['市净率'].iloc[-10]
        
        features.extend([pe_change, pb_change])
        
        # 14-18. 持仓状态特征
        position_ratio = current_position
        cash_ratio = 1 - current_position
        
        # 计算10日回撤
        if len(close) >= 10:
            equity = close.iloc[-10:]
            peak = equity.expanding().max()
            drawdown = (equity - peak) / peak
            drawdown_10d = drawdown.min()
        else:
            drawdown_10d = 0
        
        # 计算10日夏普比率
        if len(close) >= 10:
            returns = close.pct_change().dropna().iloc[-10:]
            sharpe = returns.mean() / (returns.std() + 1e-10) * np.sqrt(252)
        else:
            sharpe = 0
        
        # 市场状态（简单分类）
        market_regime = 0
        if len(close) >= 20:
            sma_20 = close.iloc[-20:].mean()
            sma_10 = close.iloc[-10:].mean()
            if sma_10 > sma_20:
                market_regime = 1  # 上升趋势
            elif sma_10 < sma_20:
                market_regime = -1  # 下降趋势
        
        features.extend([position_ratio, cash_ratio, drawdown_10d, sharpe, market_regime])
        
        features = np.array(features)
        
        # 标准化
        features_scaled = (features - self.scaler_mean) / (self.scaler_scale + 1e-10)
        
        # 冷启动处理：如果数据不足，用历史均值填充
        if historical_means is not None:
            for i in range(len(features_scaled)):
                if np.isnan(features_scaled[i]) or np.isinf(features_scaled[i]):
                    features_scaled[i] = historical_means[i]
        
        # 裁剪异常值
        features_scaled = np.clip(features_scaled, -5, 5)
        
        return features_scaled


class EnsembleModel:
    """集成模型 - 加载和推理多个模型"""
    
    def __init__(self, model_dir: str, device: str = 'cpu'):
        """
        初始化集成模型
        
        Args:
            model_dir: 模型目录
            device: 计算设备
        """
        self.model_dir = model_dir
        self.device = device
        self.models = {}
        self.model_weights = {}
        
    def load_models(self):
        """加载所有模型"""
        import os
        from stable_baselines3 import PPO, A2C
        
        # 加载PPO LSTM模型
        ppo_path = os.path.join(self.model_dir, 'ppo_lstm_10d_best.zip')
        if os.path.exists(ppo_path):
            try:
                self.models['ppo_lstm'] = PPO.load(ppo_path, device=self.device)
                self.model_weights['ppo_lstm'] = 0.4
                print(f"Loaded PPO LSTM model from {ppo_path}")
            except Exception as e:
                print(f"Failed to load PPO LSTM: {e}")
        
        # 加载A2C模型
        a2c_path = os.path.join(self.model_dir, 'a2c_10d_000949.zip')
        if os.path.exists(a2c_path):
            try:
                self.models['a2c'] = A2C.load(a2c_path, device=self.device)
                self.model_weights['a2c'] = 0.35
                print(f"Loaded A2C model from {a2c_path}")
            except Exception as e:
                print(f"Failed to load A2C: {e}")
        
        # 加载DQN模型
        dqn_path = os.path.join(self.model_dir, 'dqn_10d_000949_best.pt')
        if os.path.exists(dqn_path):
            try:
                # DQN模型需要自定义加载
                self.models['dqn'] = torch.load(dqn_path, map_location=self.device)
                self.model_weights['dqn'] = 0.25
                print(f"Loaded DQN model from {dqn_path}")
            except Exception as e:
                print(f"Failed to load DQN: {e}")
        
        # 归一化权重
        total_weight = sum(self.model_weights.values())
        if total_weight > 0:
            for key in self.model_weights:
                self.model_weights[key] /= total_weight
        
        print(f"Loaded {len(self.models)} models with weights: {self.model_weights}")
    
    def predict(self, features: np.ndarray) -> Tuple[float, float]:
        """
        模型预测
        
        Args:
            features: 特征向量 (180维，10天×18维)
            
        Returns:
            (目标仓位, 置信度)
        """
        if len(self.models) == 0:
            # 没有模型时返回中性仓位
            return 0.5, 0.5
        
        predictions = []
        confidences = []
        
        # 准备输入数据
        if len(features.shape) == 1:
            features = features.reshape(1, -1)
        
        for name, model in self.models.items():
            try:
                if name in ['ppo_lstm', 'a2c']:
                    # Stable Baselines3模型
                    action, _ = model.predict(features, deterministic=True)
                    # 将动作转换为仓位
                    if isinstance(action, np.ndarray):
                        action = action.item() if action.size == 1 else action[0]
                    # 假设动作空间为[-1, 1]，映射到[0, 1]
                    position = (action + 1) / 2
                    predictions.append(position)
                    confidences.append(self.model_weights[name])
                    
                elif name == 'dqn':
                    # DQN模型
                    with torch.no_grad():
                        state_tensor = torch.FloatTensor(features).to(self.device)
                        q_values = model(state_tensor)
                        action = q_values.argmax(dim=1).item()
                        # 将离散动作转换为仓位
                        position = action / 10  # 假设10个离散动作
                        predictions.append(position)
                        confidences.append(self.model_weights[name])
            except Exception as e:
                print(f"Prediction error for {name}: {e}")
                continue
        
        if len(predictions) == 0:
            return 0.5, 0.5
        
        # 加权平均
        total_weight = sum(confidences)
        if total_weight > 0:
            target_position = sum(p * c for p, c in zip(predictions, confidences)) / total_weight
            confidence = total_weight / len(self.models) if self.models else 0.5
        else:
            target_position = 0.5
            confidence = 0.5
        
        # 限制仓位范围
        target_position = np.clip(target_position, 0, 1)
        
        return target_position, confidence


class TradingAgent:
    """
    实时交易Agent
    实现每日收盘后的实时推理流程
    """
    
    def __init__(self,
                 stock_code: str,
                 feature_config_path: str,
                 scaler_path: str,
                 model_dir: str,
                 output_dir: str = './output',
                 initial_position: float = 0.0,
                 capital: float = 100000.0):
        """
        初始化交易Agent
        
        Args:
            stock_code: 股票代码
            feature_config_path: 特征配置文件路径
            scaler_path: Scaler参数文件路径
            model_dir: 模型目录
            output_dir: 输出目录
            initial_position: 初始仓位
            capital: 初始资金
        """
        self.stock_code = stock_code
        self.output_dir = output_dir
        self.current_position = initial_position
        self.capital = capital
        
        # 加载配置
        with open(feature_config_path, 'r') as f:
            self.config = json.load(f)
        
        # 加载Scaler参数
        with open(scaler_path, 'rb') as f:
            scaler_data = pickle.load(f)
        
        # 初始化特征工程
        self.feature_engineer = FeatureEngineer(scaler_data)
        
        # 初始化集成模型
        self.ensemble_model = EnsembleModel(model_dir)
        self.ensemble_model.load_models()
        
        # 初始化风控管理器
        self.risk_manager = RiskManager(
            initial_capital=capital,
            trade_history_file=f"{output_dir}/trade_history.csv"
        )
        
        # 特征缓存（用于构建10日窗口）
        self.feature_cache: List[np.ndarray] = []
        self.max_cache_size = 10
        
        # 历史均值（用于冷启动）
        self.historical_means = np.zeros(18)
        
        # 交易记录
        self.trade_records: List[Dict] = []
    
    def update_feature_cache(self, features: np.ndarray):
        """更新特征缓存"""
        self.feature_cache.append(features)
        if len(self.feature_cache) > self.max_cache_size:
            self.feature_cache.pop(0)
    
    def build_feature_window(self) -> np.ndarray:
        """
        构建10日特征窗口
        
        Returns:
            180维特征向量 (10天 × 18维)
        """
        if len(self.feature_cache) == 0:
            # 完全冷启动，使用历史均值
            return np.tile(self.historical_means, self.max_cache_size)
        
        if len(self.feature_cache) < self.max_cache_size:
            # 部分冷启动，用历史均值填充
            n_missing = self.max_cache_size - len(self.feature_cache)
            padding = [self.historical_means] * n_missing
            features = padding + self.feature_cache
        else:
            features = self.feature_cache
        
        return np.concatenate(features)
    
    def calculate_stop_loss(self, df: pd.DataFrame, atr_multiplier: float = 2.0) -> float:
        """
        计算止损价格
        
        Args:
            df: 行情数据
            atr_multiplier: ATR倍数
            
        Returns:
            止损价格
        """
        close = df['收盘价']
        high = df['最高价']
        low = df['最低价']
        
        # 计算ATR
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=10).mean().iloc[-1]
        
        current_price = close.iloc[-1]
        
        # 多头止损：当前价格 - 2×ATR
        stop_loss = current_price - atr_multiplier * atr
        
        return max(stop_loss, current_price * 0.85)  # 最大15%止损
    
    def run_inference(self, 
                      df_15d: pd.DataFrame,
                      trade_date: str = None) -> TradeSignal:
        """
        执行实时推理
        
        Args:
            df_15d: 最近15日行情数据
            trade_date: 交易日期
            
        Returns:
            TradeSignal: 交易信号
        """
        if trade_date is None:
            trade_date = df_15d['交易所行情日期'].iloc[-1]
        
        print(f"\n{'='*60}")
        print(f"实时推理 - {self.stock_code} - {trade_date}")
        print(f"{'='*60}")
        
        # 1. 生成当日特征
        daily_features = self.feature_engineer.generate_features(
            df_15d, 
            current_position=self.current_position,
            historical_means=self.historical_means
        )
        
        # 2. 更新特征缓存
        self.update_feature_cache(daily_features)
        print(f"特征缓存: {len(self.feature_cache)}/10 天")
        
        # 3. 构建10日特征窗口
        feature_window = self.build_feature_window()
        print(f"特征窗口形状: {feature_window.shape}")
        
        # 4. 模型推理
        target_position, confidence = self.ensemble_model.predict(feature_window)
        print(f"模型预测 - 目标仓位: {target_position*100:.1f}%, 置信度: {confidence*100:.1f}%")
        
        # 5. 计算止损价格
        stop_loss_price = self.calculate_stop_loss(df_15d)
        current_price = df_15d['收盘价'].iloc[-1]
        print(f"当前价格: {current_price:.2f}, 止损价格: {stop_loss_price:.2f}")
        
        # 6. 风控检查
        risk_result = self.risk_manager.check_risk(
            df_15d=df_15d,
            model_confidence=confidence,
            current_position=self.current_position,
            target_position=target_position,
            trade_date=trade_date
        )
        
        # 打印风控报告
        risk_report = create_risk_report(risk_result, self.stock_code, trade_date)
        print(risk_report)
        
        # 7. 根据风控结果调整目标仓位
        if not risk_result.passed:
            # 未通过风控，保持当前仓位或减仓
            target_position = min(target_position, self.current_position)
            action = 'hold' if target_position == self.current_position else 'sell'
        else:
            # 通过风控
            if target_position > self.current_position + 0.05:
                action = 'buy'
            elif target_position < self.current_position - 0.05:
                action = 'sell'
            else:
                action = 'hold'
        
        # 8. 创建交易信号
        signal = TradeSignal(
            date=trade_date,
            stock_code=self.stock_code,
            action=action,
            target_position=target_position,
            current_position=self.current_position,
            confidence=confidence,
            stop_loss_price=stop_loss_price,
            risk_result=risk_result,
            features=feature_window
        )
        
        return signal
    
    def generate_trade_instruction(self, signal: TradeSignal, 
                                   current_price: float) -> TradeInstruction:
        """
        生成交易指令
        
        Args:
            signal: 交易信号
            current_price: 当前价格
            
        Returns:
            TradeInstruction: 交易指令
        """
        # 计算交易股数
        position_diff = signal.target_position - signal.current_position
        
        if abs(position_diff) < 0.05:
            shares = 0
            reason = "仓位变化小于5%，不执行交易"
        else:
            target_value = self.capital * signal.target_position
            current_value = self.capital * signal.current_position
            value_diff = target_value - current_value
            
            if position_diff > 0:
                # 买入
                shares = int(value_diff / current_price / 100) * 100  # 整手
                reason = f"模型预测仓位{signal.target_position*100:.1f}% > 当前仓位{signal.current_position*100:.1f}%"
            else:
                # 卖出
                shares = int(abs(value_diff) / current_price / 100) * 100
                shares = -shares  # 负号表示卖出
                reason = f"模型预测仓位{signal.target_position*100:.1f}% < 当前仓位{signal.current_position*100:.1f}%"
        
        instruction = TradeInstruction(
            date=signal.date,
            stock_code=signal.stock_code,
            action=signal.action,
            shares=shares,
            target_position=signal.target_position,
            stop_loss_price=signal.stop_loss_price,
            confidence=signal.confidence,
            reason=reason
        )
        
        return instruction
    
    def execute_trade(self, instruction: TradeInstruction, 
                      current_price: float) -> bool:
        """
        执行交易
        
        Args:
            instruction: 交易指令
            current_price: 当前价格
            
        Returns:
            是否执行成功
        """
        if instruction.shares == 0:
            print(f"不执行交易: {instruction.reason}")
            return False
        
        # 更新仓位
        old_position = self.current_position
        
        if instruction.action == 'buy':
            self.current_position = instruction.target_position
            print(f"买入 {instruction.shares} 股 @ {current_price:.2f}")
        elif instruction.action == 'sell':
            self.current_position = instruction.target_position
            print(f"卖出 {abs(instruction.shares)} 股 @ {current_price:.2f}")
        
        # 记录交易
        self.risk_manager.record_trade(
            date=instruction.date,
            action=instruction.action,
            position_before=old_position,
            position_after=self.current_position,
            price=current_price,
            confidence=instruction.confidence
        )
        
        # 保存交易记录
        record = {
            'date': instruction.date,
            'stock_code': instruction.stock_code,
            'action': instruction.action,
            'shares': instruction.shares,
            'price': current_price,
            'target_position': instruction.target_position,
            'stop_loss': instruction.stop_loss_price,
            'confidence': instruction.confidence,
            'reason': instruction.reason
        }
        self.trade_records.append(record)
        
        return True
    
    def save_trade_records(self):
        """保存交易记录到CSV"""
        if self.trade_records:
            df = pd.DataFrame(self.trade_records)
            output_path = f"{self.output_dir}/trade_records_{self.stock_code}.csv"
            df.to_csv(output_path, index=False)
            print(f"交易记录已保存: {output_path}")
    
    def run_daily(self, df_latest: pd.DataFrame) -> Optional[TradeInstruction]:
        """
        每日收盘后执行一次
        
        Args:
            df_latest: 最新行情数据（至少15日）
            
        Returns:
            TradeInstruction: 交易指令，如果不交易则返回None
        """
        # 确保数据足够
        if len(df_latest) < 15:
            print(f"数据不足: {len(df_latest)} < 15日")
            return None
        
        # 执行推理
        signal = self.run_inference(df_latest)
        
        # 生成交易指令
        current_price = df_latest['收盘价'].iloc[-1]
        instruction = self.generate_trade_instruction(signal, current_price)
        
        # 执行交易
        executed = self.execute_trade(instruction, current_price)
        
        # 打印交易指令
        print(f"\n{'='*60}")
        print("交易指令")
        print(f"{'='*60}")
        print(f"日期: {instruction.date}")
        print(f"股票: {instruction.stock_code}")
        print(f"动作: {instruction.action}")
        print(f"股数: {instruction.shares}")
        print(f"目标仓位: {instruction.target_position*100:.1f}%")
        print(f"止损价: {instruction.stop_loss_price:.2f}")
        print(f"置信度: {instruction.confidence*100:.1f}%")
        print(f"理由: {instruction.reason}")
        print(f"{'='*60}")
        
        return instruction if executed else None


def main():
    """主函数 - 示例用法"""
    import os
    
    # 配置路径
    base_dir = '/mnt/okcomputer/output'
    stock_code = '000949'
    
    config = {
        'stock_code': stock_code,
        'feature_config_path': f'{base_dir}/feature_config_10d.json',
        'scaler_path': f'{base_dir}/scaler_10d_{stock_code}.pkl',
        'model_dir': f'{base_dir}/models',
        'output_dir': base_dir,
        'initial_position': 0.0,
        'capital': 100000.0
    }
    
    # 初始化Agent
    agent = TradingAgent(**config)
    
    # 加载历史数据
    df = pd.read_csv(f'{base_dir}/sz.000949_complete_1999_2026.csv')
    df.columns = [c.replace('﻿', '') for c in df.columns]  # 去除BOM
    
    # 使用最近的数据进行测试
    df_test = df.tail(20).copy()
    
    # 执行每日推理
    instruction = agent.run_daily(df_test)
    
    # 保存交易记录
    agent.save_trade_records()
    
    return agent, instruction


if __name__ == "__main__":
    agent, instruction = main()
