import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_kldivloss_kernel(X, Target, Out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    t = tl.load(Target + offs, mask=mask, other=0.0)
    # KLDivLoss default: log_target = True, reduction = 'mean'
    # element = target * (log(target) - input); input = sigmoid(x)
    # For target == 0 the contribution is 0 (limit of t*log(t) -> 0).
    s = tl.sigmoid(x)
    safe_t = tl.where(t > 0, t, 1.0)
    log_t = tl.log(safe_t)
    elem = t * (log_t - s)
    elem = tl.where(t > 0, elem, 0.0)
    total = tl.sum(elem)
    loss = total / N
    tl.store(Out, loss)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        out = torch.empty((), device=x.device, dtype=torch.float32)
        N = x.numel()
        BLOCK = triton.next_power_of_2(N)
        _sigmoid_kldivloss_kernel[(1,)](
            x, target, out, N, BLOCK=BLOCK,
        )
        return out
