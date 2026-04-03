import torch

class FuturesIndicators:
    @staticmethod
    def momentum(close, window=20):
        # 计算 MA 后，长度会减少 window - 1
        ma = torch.mean(close.unfold(1, window, 1), dim=-1) 
        # 关键修正：对 close 进行切片，跳过前 (window - 1) 个点
        close_aligned = close[:, window-1:] 
        dev = (close_aligned - ma) / (ma + 1e-9)
        return dev

    @staticmethod
    def volatility(close, window=20):
        """波动率：价格的标准差"""
        if close.shape[1] < window:
            return torch.zeros_like(close)
        pad = torch.zeros((close.shape[0], window-1), device=close.device)
        c_pad = torch.cat([pad, close[:, :-window+1]], dim=1)
        std = c_pad.unfold(1, window, 1).std(dim=-1)
        return std / (close.mean(dim=1, keepdim=True) + 1e-9)

    @staticmethod
    def volume_pressure(volume, close, open_, high, low):
        """成交量压力：结合价格变化的成交量强度"""
        range_hl = high - low + 1e-9
        body = close - open_
        price_strength = body / range_hl
        vol_norm = (volume - volume.mean(dim=1, keepdim=True)) / (volume.std(dim=1, keepdim=True) + 1e-6)
        return price_strength * torch.tanh(vol_norm)

    @staticmethod
    def open_interest_change(open_interest):
        """持仓量变化"""
        oi_prev = torch.roll(open_interest, 1, dims=1)
        oi_chg = (open_interest - oi_prev) / (oi_prev + 1e-9)
        return torch.clamp(oi_chg, -0.5, 0.5)

    @staticmethod
    def trend_strength(close, short=5, long=20):
        """趋势强度：短期均线与长期均线的距离"""
        def ma(data, window):
            if data.shape[1] < window:
                return data
            pad = torch.zeros((data.shape[0], window-1), device=data.device)
            d_pad = torch.cat([pad, data[:, :-window+1]], dim=1)
            return d_pad.unfold(1, window, 1).mean(dim=-1)

        ma_short = ma(close, short)
        ma_long = ma(close, long)
        # 对齐长度：裁剪 ma_short 到 ma_long 的长度
        align_offset = long - short
        ma_short_aligned = ma_short[:, align_offset:]

        return (ma_short_aligned - ma_long) / (ma_long + 1e-9)

class FeatureEngineer:
    INPUT_DIM = 6

    @staticmethod
    def compute_features(raw_dict):
        c = raw_dict['close']
        o = raw_dict['open']
        h = raw_dict['high']
        l = raw_dict['low']
        v = raw_dict['volume']
        oi = raw_dict['open_interest']

        # 计算收益率
        ret = torch.log(c / (torch.roll(c, 1, dims=1) + 1e-9))

        # 计算各类技术指标
        momentum = FuturesIndicators.momentum(c)
        vol = FuturesIndicators.volatility(c)
        vol_pressure = FuturesIndicators.volume_pressure(v, c, o, h, l)
        oi_chg = FuturesIndicators.open_interest_change(oi)
        trend = FuturesIndicators.trend_strength(c)

        # 对齐所有特征到最短长度（最大窗口为20，所以去掉前19个元素）
        max_window = 20
        align_offset = max_window - 1
        ret = ret[:, align_offset:]
        vol_pressure = vol_pressure[:, align_offset:]
        oi_chg = oi_chg[:, align_offset:]

        # 鲁棒标准化（基于中位数）
        def robust_norm(t):
            median = torch.nanmedian(t, dim=1, keepdim=True)[0]
            mad = torch.nanmedian(torch.abs(t - median), dim=1, keepdim=True)[0] + 1e-6
            norm = (t - median) / mad
            return torch.clamp(norm, -5.0, 5.0)

        features = torch.stack([
            robust_norm(ret),
            robust_norm(momentum),
            robust_norm(vol),
            robust_norm(vol_pressure),
            robust_norm(oi_chg),
            robust_norm(trend)
        ], dim=1)

        return features