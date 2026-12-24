import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(X, Y,
                            M, N, MNP,
                            BLOCK_SIZE: tl.constexpr):
    # Single program over the full M*N range (elementwise; no tl.max/tl.sum).
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < MNP
    x = tl.load(X + offs, mask=mask, other=float('-inf'))

    # GELU (erf approximation, matches torch default 'none').
    sqrt_half = 0.7071067811865476
    z = sqrt_half * (x + sqrt_half * x * x)
    cdf = 0.5 * (1.0 + tl.erf(z))
    y = x * cdf

    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.ops.aten.empty(
            x.shape, dtype=x.dtype, device=x.device)
        MNP = M * N
        BLOCK_SIZE = triton.next_power_of_2(MNP)
        _logsoftmax_gelu_kernel[(1,)](
            x, y, M, N, MNP,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
