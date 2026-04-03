import torch

class FuturesBacktest:
    """期货回测引擎"""
    def __init__(self):
        self.base_fee = 0.0003  # 期货手续费（约万三）
        self.slippage = 0.0002  # 滑点成本

    def evaluate(self, factors, raw_data, target_ret):
        """
        评估因子表现
        factors: (1, T) 因子值
        raw_data: 原始数据字典（保留用于扩展）
        target_ret: (1, T) 目标收益率
        """
        _ = raw_data  # 保留参数用于未来扩展
        # 将因子归一化到 0~1 之间
        signal = torch.sigmoid(factors)

        # 使用因子值进行做多/做空决策
        # signal > 0.6 时做多，signal < 0.4 时做空，否则空仓
        long_position = (signal > 0.6).float()
        short_position = (signal < 0.4).float()
        position = long_position - short_position  # 1=做多, -1=做空, 0=空仓

        # 计算交易成本
        prev_pos = torch.roll(position, 1, dims=1)
        prev_pos[:, 0] = 0
        turnover = torch.abs(position - prev_pos)  # 仓位变化
        tx_cost = turnover * (self.base_fee + self.slippage)

        # 计算盈亏
        gross_pnl = position * target_ret  # 毛利润
        net_pnl = gross_pnl - tx_cost  # 净利润

        # 计算累计收益
        cum_ret = net_pnl.sum(dim=1)

        # 计算最大回撤
        cum_pnl = torch.cumsum(net_pnl, dim=1)
        running_max = torch.cummax(cum_pnl, dim=1)[0]
        drawdown = (cum_pnl - running_max).min(dim=1)[0]

        # 计算夏普比率（简化版）
        sharpe = net_pnl.mean(dim=1) / (net_pnl.std(dim=1) + 1e-6)

        # 计算综合得分
        # 累计收益 - 2倍最大回撤 + 夏普比率
        score = cum_ret - 2.0 * torch.abs(drawdown) + sharpe

        # 惩罚交易频率过高的策略
        activity = turnover.sum(dim=1)
        score = torch.where(activity > len(signal[0]) * 0.5,
                           score * 0.5,  # 交易频率过高，降低得分
                           score)

        # 惩罚持仓时间过短的策略
        hold_periods = (position != 0).float().sum(dim=1)
        score = torch.where(hold_periods < 10,
                           torch.tensor(-10.0, device=score.device),
                           score)

        # 返回平均得分（因为只有一个标的）
        final_score = score.mean()

        return final_score, cum_ret.mean().item()