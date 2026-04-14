#!/usr/bin/env python3
"""PPO-LSTM股票交易模型训练脚本"""

import pandas as pd
import numpy as np
import pickle
import torch
import torch.nn as nn
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
import warnings
warnings.filterwarnings('ignore')

# 读取数据
print("Loading data...")
df = pd.read_csv('/mnt/okcomputer/output/features_10d_000949.csv')
train_df = df[df['split'] == 'train'].copy()
val_df = df[df['split'] == 'val'].copy()
test_df = df[df['split'] == 'test'].copy()
print(f"Data loaded - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

# 简化版股票交易环境
class SimpleStockEnv(gym.Env):
    def __init__(self, df, initial_balance=20000):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.feature_cols = [col for col in df.columns if col not in ['date', 'split']]
        self.initial_balance = initial_balance
        self.current_step = 0
        self.balance = initial_balance
        self.position = 0.0
        self.returns = []
        
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, 
                                           shape=(len(self.feature_cols) + 2,), dtype=np.float32)
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.balance = self.initial_balance
        self.position = 0.0
        self.returns = []
        return self._get_obs(), {}
    
    def _get_obs(self):
        features = self.df.loc[self.current_step, self.feature_cols].values.astype(np.float32)
        return np.concatenate([features, [self.position, self.balance / self.initial_balance]])
    
    def step(self, action):
        price_change = self.df.loc[self.current_step, 't0_f0'] * 0.01
        
        if action == 1:  # 买入
            self.position = min(1.0, self.position + 0.33)
        elif action == 2:  # 卖出
            self.position = max(0.0, self.position - 0.33)
        
        portfolio = self.balance * (1 + self.position * price_change)
        
        if len(self.returns) > 0:
            ret = (portfolio - self.balance) / self.balance
        else:
            ret = 0.0
        self.returns.append(ret)
        
        # 10日夏普比率奖励
        if len(self.returns) >= 10:
            recent_returns = self.returns[-10:]
            sharpe = np.mean(recent_returns) / (np.std(recent_returns) + 1e-8) * np.sqrt(252)
        else:
            sharpe = 0.0
        
        reward = sharpe
        
        # 回撤惩罚
        if len(self.returns) > 0:
            cum_returns = np.cumprod(1 + np.array(self.returns))
            peak = np.maximum.accumulate(cum_returns)
            drawdown = (peak[-1] - cum_returns[-1]) / peak[-1] if peak[-1] > 0 else 0
            if drawdown > 0.03:
                reward -= (drawdown - 0.03) * 5
        
        self.current_step += 1
        terminated = self.current_step >= len(self.df) - 1
        
        return self._get_obs(), reward, terminated, False, {'sharpe': sharpe}

# 简化的LSTM特征提取器
class SimpleLSTMExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=32):
        super().__init__(observation_space, features_dim)
        
        self.lstm = nn.LSTM(input_size=18, hidden_size=64, num_layers=1, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(64 + 2, features_dim),
            nn.ReLU()
        )
    
    def forward(self, obs):
        batch_size = obs.shape[0]
        features = obs[:, :-2].view(batch_size, 10, 18)
        position = obs[:, -2:]
        
        lstm_out, (h_n, _) = self.lstm(features)
        combined = torch.cat([h_n[-1], position], dim=1)
        return self.fc(combined)

# 创建环境
print("Creating environment...")
train_env = DummyVecEnv([lambda: Monitor(SimpleStockEnv(train_df))])

# 创建模型
print("Creating PPO model...")
model = PPO(
    'MlpPolicy',
    train_env,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=3,
    gamma=0.95,
    gae_lambda=0.9,
    clip_range=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    verbose=1,
    policy_kwargs={
        'features_extractor_class': SimpleLSTMExtractor,
        'features_extractor_kwargs': {'features_dim': 32},
        'net_arch': [32, 16]
    }
)

# 训练模型
print("Training...")
model.learn(total_timesteps=50000)

# 保存模型
print("Saving model...")
model.save('/mnt/okcomputer/output/models/ppo_lstm_10d_best')
print("Model saved!")

# 评估模型
print("\nEvaluating on validation set...")
val_env = SimpleStockEnv(val_df)
obs, _ = val_env.reset()
returns = []
sharpe_values = []
done = False

while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = val_env.step(action)
    returns.append(info['sharpe'])
    sharpe_values.append(info['sharpe'])
    done = terminated or truncated

avg_sharpe = np.mean(sharpe_values) if sharpe_values else 0
print(f"Validation Sharpe Ratio: {avg_sharpe:.4f}")

# 评估测试集
print("\nEvaluating on test set...")
test_env = SimpleStockEnv(test_df)
obs, _ = test_env.reset()
test_returns = []
test_sharpe = []
done = False

while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = test_env.step(action)
    test_returns.append(info['sharpe'])
    test_sharpe.append(info['sharpe'])
    done = terminated or truncated

avg_test_sharpe = np.mean(test_sharpe) if test_sharpe else 0
print(f"Test Sharpe Ratio: {avg_test_sharpe:.4f}")

# 保存训练日志
import csv
with open('/mnt/okcomputer/output/models/training_log_ppo.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['metric', 'value'])
    writer.writerow(['validation_sharpe', avg_sharpe])
    writer.writerow(['test_sharpe', avg_test_sharpe])
    writer.writerow(['train_steps', 50000])

print("\nTraining log saved!")
print(f"\nFinal Results:")
print(f"  Best Validation Sharpe: {avg_sharpe:.4f}")
print(f"  Test Sharpe: {avg_test_sharpe:.4f}")
