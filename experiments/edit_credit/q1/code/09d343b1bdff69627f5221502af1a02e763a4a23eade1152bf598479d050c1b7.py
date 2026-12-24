import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_kl_div_kernel(X, Target, Out, N, BLOCK: tl.constexpr):
    x = tl.load(X + tl.arange(0, BLOCK))
    t = tl.load(Target + tl.arange(0, BLOCK))
    p = tl.sigmoid(x)
    # KLDivLoss default (log_target=False, reduction='mean'):
    # elementwise = target * (log(target) - input), mean over batch*support
    loss = t * (tl.log(t) - p)
    out = tl.sum(loss, axis=0) / N
    tl.store(Out, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        out = torch.empty((), device=x.device, dtype=torch.float32)
        total = x.numel()
        BLOCK = 1024
        _sigmoid_kl_div_kernel[(1,)](
            x, target, out, total, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
