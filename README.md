# AlphaGPT - 期货因子挖掘系统

基于 AI 的期货交易因子自动发现系统，专门用于从历史数据中挖掘有效的交易因子。

## 项目结构

```
AlphaGPT/
├── model_core/              # 核心 AI 模块
│   ├── alphagpt.py         # AlphaGPT Transformer 模型
│   ├── engine.py           # 因子挖掘引擎
│   ├── vm.py               # 公式执行虚拟机
│   ├── ops.py              # 数学运算库
│   ├── factors.py          # 特征工程（期货技术指标）
│   ├── data_loader.py      # 本地数据加载器
│   ├── backtest.py         # 期货回测框架
│   └── config.py           # 配置文件
├── cbot_soybean_splus.parquet  # 期货数据
└── run_factor_mining.py    # 主训练脚本
```

## 核心特性

- **AI 驱动因子发现**: 使用 Transformer 模型自动学习交易公式
- **期货专用指标**: 动量、波动率、成交量压力、持仓量变化、趋势强度
- **强化学习优化**: 基于 REINFORCE 算法优化因子表现
- **完整回测框架**: 包含交易成本、滑点、最大回撤等真实交易约束

## 快速开始

### 1. 安装依赖

```bash
pip install torch pandas numpy tqdm
```

### 2. 准备数据

确保 `cbot_soybean_splus.parquet` 文件在项目根目录，数据格式应包含以下列：
- `open`: 开盘价
- `high`: 最高价
- `low`: 最低价
- `close`: 收盘价
- `volume`: 成交量
- `open_interest`: 持仓量

### 3. 运行因子挖掘

```bash
python run_factor_mining.py
```

### 4. 查看结果

训练完成后，最佳因子公式将保存到 `best_factor_strategy.json`，包含：
- `formula`: 因子公式的 token 序列
- `score`: 因子的综合得分

## 配置说明

编辑 `model_core/config.py` 可以调整以下参数：

- `BATCH_SIZE`: 每次采样的公式数量（默认: 4096）
- `TRAIN_STEPS`: 训练步数（默认: 2000）
- `MAX_FORMULA_LEN`: 最大公式长度（默认: 12）
- `LEARNING_RATE`: 学习率（默认: 1e-3）

## 技术架构

### 1. 特征工程

系统计算 6 个期货技术指标：
- **RET**: 收益率
- **Momentum**: 价格动量
- **Volatility**: 波动率
- **Volume Pressure**: 成交量压力
- **OI Change**: 持仓量变化
- **Trend Strength**: 趋势强度

### 2. AlphaGPT 模型

基于 Transformer 的自回归模型，学习生成交易公式：
- 输入: 已生成的 token 序列
- 输出: 下一个操作 token 的概率分布
- 目标: 最大化回测得分

### 3. 虚拟机执行

StackVM 解释执行生成的公式，支持的操作包括：
- 基础运算: `ADD`, `SUB`, `MUL`, `DIV`
- 比较运算: `GT`, `LT`
- 逻辑运算: `AND`, `OR`
- 特征操作: `LOAD` 加载特征
- 控制流: `GATE`, `JUMP`

### 4. 回测评估

评估因子表现时考虑：
- 交易成本（手续费 + 滑点）
- 最大回撤
- 夏普比率
- 交易频率
- 持仓时间

## 工作原理

1. **数据加载**: 从本地 parquet 文件加载期货数据
2. **特征计算**: 计算技术指标并标准化
3. **公式生成**: AlphaGPT 生成交易公式序列
4. **虚拟机执行**: StackVM 执行公式，生成因子值
5. **回测评估**: 使用历史数据评估因子表现
6. **策略优化**: 根据得分优化模型参数
7. **迭代发现**: 重复步骤 3-6，发现最佳因子

## 示例输出

```
============================================================
AlphaGPT - 期货因子挖掘系统
============================================================
设备: cuda
数据路径: /path/to/cbot_soybean_splus.parquet
训练步数: 2000
批次大小: 4096
============================================================

Loading data from /path/to/cbot_soybean_splus.parquet...
Data Ready. Shape: torch.Size([1, 6, 8558])
Date range: 1991-11-18 to 2026-01-01
Total samples: 8558

🚀 Starting Futures Factor Mining...
[!] New Best: Score 2.3456 | Ret 15.23% | Formula [5, 2, 8, 3, 11, 7]
[!] New Best: Score 2.5678 | Ret 18.45% | Formula [5, 2, 8, 3, 11, 7, 4]
...

✅ Training Complete! Best Score: 2.5678
📁 Saved to best_factor_strategy.json
```

## 注意事项

- 本系统仅供学习研究使用
- 历史表现不代表未来收益
- 实盘交易前请进行充分回测和风险管理
- 建议在模拟环境中验证策略有效性

## 许可证

MIT License
