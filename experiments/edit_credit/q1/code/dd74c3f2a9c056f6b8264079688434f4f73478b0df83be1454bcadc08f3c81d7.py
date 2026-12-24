import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(X, Y, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * M
    ybase = Y + row * M

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    x = tl.load(base + offs, mask=mask, other=float('-inf'))

    # ---- log-softmax over dim=1 (features) ----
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
            M, N = x.shape
        else:
            M = x.shape[0]
            N = x.numel() // M
        y = torch.empty_like(x)

        BLOCK_N = triton.next_power_of_2(N)
        _logsoftmax_gelu_kernel[(M,)](x, y, M, N, BLOCK_N=BLOCK_N)

        return y.reshape(shape)
