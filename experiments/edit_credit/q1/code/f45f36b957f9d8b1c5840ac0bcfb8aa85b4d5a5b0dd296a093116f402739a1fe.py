import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_log_softmax_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))

    # SiLU(x) = x * sigmoid(x)
    sig = tl.sigmoid(x)
    silu = x * sig

    m = tl.max(silu, 0)
    e = tl.exp(silu - m)
    s = tl.sum(e, 0)
    logsumexp = m + tl.log(s)

    out = tl.log(e) - tl.log(s)
    tl.store(Y + row * N + offs, out, mask=mask)


def _next_pow2(n):
    return max(1, triton.next_power_of_2(n))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 1:
            M, N = 1, x.numel()
        else:
            M = x.shape[0]
            N = x.numel() // M
        y = torch.empty_like(x)
        BLOCK_SIZE = _next_pow2(N)
        grid = (M,)
        _silu_log_softmax_kernel[grid](x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
        if shape == (N,):
            y = y.reshape(shape)
        return y
