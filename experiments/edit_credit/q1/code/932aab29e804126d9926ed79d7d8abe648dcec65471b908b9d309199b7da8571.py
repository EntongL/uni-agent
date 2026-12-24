import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_kldivloss_kernel(X, Target, Out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(X + offs)
    t = tl.load(Target + offs)
    # KLDivLoss default: log_target = True, reduction = 'mean'
    # element = target * (log(target) - input)
    # input here is sigmoid(x)
    s = tl.sigmoid(x)
    # log(target); target from softmax so > 0
    log_t = tl.log(t)
    elem = t * (log_t - s)
    total = tl.sum(elem)
    # mean reduction over all N elements
    loss = total / N
    tl.store(Out, loss)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        out = torch.empty((), device=x.device, dtype=torch.float32)
        N = x.numel()
        # BLOCK must be >= N and power of two
        BLOCK = triton.next_power_of_2(N)
        _sigmoid_kldivloss_kernel[(1,)](
            x, target, out, N, BLOCK=BLOCK,
        )
        return out
