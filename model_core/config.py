import torch
from pathlib import Path

class ModelConfig:
    # 设备配置
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 数据路径
    DATA_PATH = Path(__file__).parent.parent / "cbot_soybean_splus.parquet"

    # 训练配置
    BATCH_SIZE = 4096  # 每次采样的公式数量
    TRAIN_STEPS = 200  # 训练步数
    MAX_FORMULA_LEN = 12  # 最大公式长度
    LEARNING_RATE = 1e-3  # 学习率

    # 模型配置
    INPUT_DIM = 6  # 输入特征维度
    VOCAB_SIZE = 30  # 操作词表大小
    HIDDEN_DIM = 128  # Transformer 隐藏层维度
    N_HEADS = 4  # 注意力头数
    N_LAYERS = 4  # Transformer 层数

    # 回测配置
    MIN_HOLD_PERIODS = 10  # 最小持仓期数
    MAX_TURNOVER_RATIO = 0.5  # 最大换手率比例