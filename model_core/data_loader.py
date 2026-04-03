import pandas as pd
import torch
import numpy as np
from pathlib import Path
from .config import ModelConfig
from .factors import FeatureEngineer

class FuturesDataLoader:
    def __init__(self, parquet_path: str = None):
        self.parquet_path = parquet_path or Path(__file__).parent.parent / "cbot_soybean_splus.parquet"
        self.feat_tensor = None
        self.raw_data_cache = None
        self.target_ret = None

    def load_data(self):
        """从本地 parquet 文件加载期货数据"""
        print(f"Loading data from {self.parquet_path}...")
        df = pd.read_parquet(self.parquet_path)

        # 确保索引是日期类型
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)

        # 转换为 PyTorch 张量 (1, T) 格式
        def to_tensor(col):
            values = df[col].values.astype(np.float32)
            return torch.tensor(values, dtype=torch.float32, device=ModelConfig.DEVICE).unsqueeze(0)

        self.raw_data_cache = {
            'open': to_tensor('open'),
            'high': to_tensor('high'),
            'low': to_tensor('low'),
            'close': to_tensor('close'),
            'volume': to_tensor('volume'),
            'open_interest': to_tensor('open_interest')
        }

        # 计算特征
        self.feat_tensor = FeatureEngineer.compute_features(self.raw_data_cache)

        # 计算目标收益率（2期后的收益）
        close = self.raw_data_cache['close']
        t1 = torch.roll(close, -1, dims=1)
        t2 = torch.roll(close, -2, dims=1)
        self.target_ret = torch.log(t2 / (t1 + 1e-9))
        self.target_ret[:, -2:] = 0.0

        # 对齐 target_ret 与 feat_tensor 的长度（去掉前19个元素）
        max_window = 20
        align_offset = max_window - 1
        self.target_ret = self.target_ret[:, align_offset:]

        print(f"Data Ready. Shape: {self.feat_tensor.shape}")
        print(f"Date range: {df.index[0]} to {df.index[-1]}")
        print(f"Total samples: {len(df)}")