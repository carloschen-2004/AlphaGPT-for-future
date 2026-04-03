#!/usr/bin/env python3
"""
AlphaGPT 期货因子挖掘主脚本

使用 AlphaGPT 自动发现期货交易因子
"""

import sys
from pathlib import Path

# 添加 model_core 到路径
sys.path.insert(0, str(Path(__file__).parent))

from model_core.engine import AlphaEngine
from model_core.config import ModelConfig

def main():
    print("=" * 60)
    print("AlphaGPT - 期货因子挖掘系统")
    print("=" * 60)
    print(f"设备: {ModelConfig.DEVICE}")
    print(f"数据路径: {ModelConfig.DATA_PATH}")
    print(f"训练步数: {ModelConfig.TRAIN_STEPS}")
    print(f"批次大小: {ModelConfig.BATCH_SIZE}")
    print("=" * 60)
    print()

    # 创建并运行引擎
    engine = AlphaEngine()
    engine.train()

if __name__ == "__main__":
    main()
