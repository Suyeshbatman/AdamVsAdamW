from dataclasses import dataclass
import math

@dataclass
class AdamConfig:
    lr: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay_l2: float = 0.0  # coupled L2 (adds λθ to gradient)

class AdamScratch:
    def __init__(self, params: list[float], cfg: AdamConfig = AdamConfig()):
        self.params = [float(p) for p in params]
        self.cfg = cfg
        self.t = 0
        self.m = [0.0 for _ in self.params]
        self.v = [0.0 for _ in self.params]

    def step(self, grads: list[float]):
        self.t += 1
        b1, b2 = self.cfg.betas
        for i, (p, g) in enumerate(zip(self.params, grads)):
            if self.cfg.weight_decay_l2 > 0.0:
                g = g + self.cfg.weight_decay_l2 * p
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * (g * g)
            m_hat = self.m[i] / (1 - b1 ** self.t)
            v_hat = self.v[i] / (1 - b2 ** self.t)
            self.params[i] = p - self.cfg.lr * m_hat / (math.sqrt(v_hat) + self.cfg.eps)

    def get_params(self) -> list[float]:
        return list(self.params)
