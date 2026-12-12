import math
import torch
from torch.optim import Optimizer
from collections.abc import Callable

class AdamW(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01
    ):
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay
        }

        super().__init__(params, defaults)

    @torch.no_grad                                      # disabled grad tracing
    def step(self, closure: Callable | None = None):
        # 1. Determine if there is need to recalculate loss by closure()
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # 2. Perform updates to groups of parameters
        for group in self.param_groups:
            # 2.1. getting group hyperparameters
            lr = group["lr"]
            beta1, beta2 = group["betas"]   
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            # 2.2. update every parameters in the group
            for p in group["params"]:
                if p.grad is None:
                    continue     # indicates no need for update
                g = p.grad

                # 2.3. Getting current state information
                state = self.state[p]
                if len(state) == 0:     # indicates first round, need for initilization
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)

                state["t"] += 1
                t = state["t"]
                m = state["m"]      # 1st momentum
                v = state["v"]      # 2nd momentum

                # 2.4. updates momentums in-place
                m.mul_(beta1).add_(g, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1 - beta2)

                # 2.5. calculating corrected lr
                bias_correction1 = 1 - beta1 ** t
                bias_correction2 = 1 - beta2 ** t
                adjusted_lr = (
                    lr * math.sqrt(bias_correction2)
                    / bias_correction1
                )

                # 2.6. perform parameter update in-place
                denom = v.sqrt().add_(eps)
                p.addcdiv_(m, denom, value=-adjusted_lr)

                # 2.7. perform weight decay
                p.mul_(1 - lr * weight_decay)

        return loss