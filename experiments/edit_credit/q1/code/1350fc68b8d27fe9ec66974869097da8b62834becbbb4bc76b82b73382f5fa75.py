import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_kernel(X, TARGET, OUT, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    t = tl.load(TARGET + offs, mask=mask, other=0.0).to(tl.float32)
    # log(sigmoid(x)) = -log(1 + exp(-x)) = -softplus(-x)
    log_sigmoid = -tl.log(1.0 + tl.exp(-x))
    loss = t * (log_sigmoid - x)
    total = tl.sum(loss, axis=0)
    val = total / N
    tl.store(OUT, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        out = torch.empty((), device=x.device, dtype=x.dtype)
        n = x.numel()
        block = 1024
        _kl_kernel[(1,)](x, target, out, n, BLOCK=block)
        return out
