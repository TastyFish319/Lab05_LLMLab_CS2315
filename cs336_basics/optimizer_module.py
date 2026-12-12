import math
import torch
import torch.nn as nn
from torch.optim import Optimizer
from collections.abc import Callable, Iterable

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

def cosine_lr(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int
) -> float:
    # 1. Linear warmup
    if it < warmup_iters:
        return max_learning_rate * it / warmup_iters

    # 2. Cosine annealing
    elif it <= cosine_cycle_iters:
        progress = (
            (it - warmup_iters)
            / (cosine_cycle_iters - warmup_iters)
        )

        return min_learning_rate + (
            0.5 * (1 + math.cos(math.pi * progress))
            * (max_learning_rate - min_learning_rate)
        )

    # 3. Post-annealing
    else:
        return min_learning_rate

@torch.no_grad()
def gradient_clip(
    parameters: Iterable[nn.Parameter],
    max_l2_norm: float
) -> None:
    # 1. Collect valid gradients
    grads = [
        p.grad for p in parameters
        if p.grad is not None
    ]

    if not grads:
        return

    # 2. Compute the global L2 norm
    total_norm = torch.linalg.vector_norm(
        torch.stack([
            torch.linalg.vector_norm(g, ord=2)
            for g in grads
        ]),
        ord=2
    )

    # 3. Compute the clipping coefficient
    clip_coef = max_l2_norm / (total_norm + 1e-6)
    clip_coef = torch.clamp(clip_coef, max=1.0)

    # 4. Rescale gradients in place
    for g in grads:
        g.mul_(clip_coef)