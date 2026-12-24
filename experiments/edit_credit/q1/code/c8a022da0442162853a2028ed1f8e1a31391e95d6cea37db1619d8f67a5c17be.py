import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(X, Y, R, C, BLOCK_C: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * C
    ybase = Y + row * C

    offs = tl.arange(0, BLOCK_C)
    mask = offs < C

    x = tl.load(base + offs, mask=mask, other=float('-inf'))

    # ---- log-softmax over dim=1 (features / columns) ----
    xmax = tl.max(x, 0)
    xshift = x - xmax
    exp = tl.exp(xshift)
    sumexp = tl.sum(exp, 0)
    logsumexp = xmax + tl.log(sumexp)

    lsm = x - logsumexp

    # ---- GELU (default 'none' approximation) ----
    sqrt_half = 0.70710678118654752440
    erf = tl.erf(lsm * sqrt_half)
    out = 0.5 * lsm * (1.0 + erf)

    tl.store(ybase + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 2:
            R, C = x.shape
        else:
            R = x.shape[0]
            C = x.numel() // R
        y = torch.empty_like(x)

        BLOCK_C = triton.next_power_of_2(C)
        _logsoftmax_gelu_kernel[(R,)](x, y, R, C, BLOCK_C=BLOCK_C)

        return y.reshape(shape)
