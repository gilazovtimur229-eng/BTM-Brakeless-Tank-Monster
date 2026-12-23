import torch
from torch.optim.optimizer import Optimizer

class BTM(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        mass: float = 0.94,
        kick: float = 2.8,
        warmup_steps: int = 100,
        weight_decay: float = 1e-4,
    ):
        defaults = dict(
            lr=lr,
            mass=mass,
            kick=kick,
            warmup_steps=warmup_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            mass = group["mass"]
            kick = group["kick"]
            warmup_steps = group["warmup_steps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["momentum"] = torch.zeros_like(p)
                    state["prev_sign"] = torch.zeros_like(p)

                step_num = state["step"]
                m = state["momentum"]
                prev_sign = state["prev_sign"]

                if step_num < warmup_steps:
                    phase_scale = kick * (1.0 - (step_num / warmup_steps) * 0.45)
                else:
                    phase_scale = max(
                        0.12, (kick * 0.5) / (1.0 + (step_num - warmup_steps) * 0.008)
                    )

                lr_base = lr * phase_scale

                if wd != 0:
                    p.mul_(1.0 - lr * wd)

                m.mul_(mass).add_(grad, alpha=1.0 - mass)
                thrust = m.mul(0.65).add(grad, alpha=0.35)
                cur_sign = torch.sign(thrust)

                same_dir = cur_sign * prev_sign
                adaptive_boost = 0.90 + 0.45 * same_dir

                p.add_(cur_sign * adaptive_boost, alpha=-lr_base)
                prev_sign.copy_(cur_sign)
                state["step"] += 1

        return loss
