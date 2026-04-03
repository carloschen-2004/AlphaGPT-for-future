import torch
from torch.distributions import Categorical
from tqdm import tqdm
import json

from .config import ModelConfig
from .data_loader import FuturesDataLoader
from .alphagpt import AlphaGPT
from .vm import StackVM
from .backtest import FuturesBacktest

class AlphaEngine:
    """因子挖掘引擎"""
    def __init__(self):
        self.loader = FuturesDataLoader()
        self.loader.load_data()

        self.model = AlphaGPT().to(ModelConfig.DEVICE)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=ModelConfig.LEARNING_RATE)

        self.vm = StackVM()
        self.bt = FuturesBacktest()

        self.best_score = -float('inf')
        self.best_formula = None

    def train(self):
        print("🚀 Starting Futures Factor Mining...")
        pbar = tqdm(range(ModelConfig.TRAIN_STEPS))

        for step in pbar:
            bs = ModelConfig.BATCH_SIZE
            inp = torch.zeros((bs, 1), dtype=torch.long, device=ModelConfig.DEVICE)

            log_probs = []
            tokens_list = []

            for _ in range(ModelConfig.MAX_FORMULA_LEN):
                logits, _ = self.model(inp)
                dist = Categorical(logits=logits)
                action = dist.sample()

                log_probs.append(dist.log_prob(action))
                tokens_list.append(action)
                inp = torch.cat([inp, action.unsqueeze(1)], dim=1)

            seqs = torch.stack(tokens_list, dim=1) # (bs, MAX_FORMULA_LEN)

            rewards = torch.zeros(bs, device=ModelConfig.DEVICE)

            for i in range(bs):
                formula = seqs[i].tolist()

                res = self.vm.execute(formula, self.loader.feat_tensor)
                # 非法公式惩罚
                if res is None:
                    rewards[i] = -5.0
                    continue

                # 公式过于稳定，没有波动性
                if res.std() < 1e-4:
                    rewards[i] = -2.0
                    continue

                score, ret_val = self.bt.evaluate(res, self.loader.raw_data_cache, self.loader.target_ret)
                rewards[i] = score

                if score.item() > self.best_score:
                    self.best_score = score.item()
                    self.best_formula = formula
                    tqdm.write(f"[!] New Best: Score {score:.4f} | Ret {ret_val:.2%} | Formula {formula}")

            # Normalize rewards: calculate advantage
            adv = (rewards - rewards.mean()) / (rewards.std() + 1e-5)

            loss = 0
            for t in range(len(log_probs)):
                loss += -log_probs[t] * adv

            loss = loss.mean()

            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

            pbar.set_postfix({'AvgRew': rewards.mean().item(), 'Best': self.best_score})

        # 保存最佳公式
        with open("best_factor_strategy.json", "w") as f:
            json.dump({
                'formula': self.best_formula,
                'score': self.best_score
            }, f, indent=2)
        print(f"\n✅ Training Complete! Best Score: {self.best_score:.4f}")
        print(f"📁 Saved to best_factor_strategy.json")

if __name__ == "__main__":
    eng = AlphaEngine()
    eng.train()