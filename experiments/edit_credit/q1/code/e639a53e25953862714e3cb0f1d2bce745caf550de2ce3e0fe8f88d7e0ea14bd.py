import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))

    # Row max via masked tl.maximum (handles masked-out lanes safely).
    x_max = tl.maximum(x, float('-inf'))
    x_max = tl.max(x_max, 0)

    # Masked lanes must contribute exactly 0 to the exp sum.
    valid = x > float('-inf')
    safe_x = tl.where(valid, x, 0.0)
    exp = tl.where(valid, tl.exp(safe_x - x_max), 0.0)
    sum_exp = tl.sum(exp, 0)

    log_softmax = safe_x - x_max - tl.log(sum_exp)

    # GELU (erf approximation, matches torch default 'none').
    sqrt_half = 0.7071067811865476
    z = sqrt_half * (log_softmax + sqrt_half * log_softmax * log_softmax)
    cdf = 0.5 * (1.0 + tl.erf(z))
    y = log_softmax * cdf

    tl.store(Y + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            x = torch.stack(x, dim=0)
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _logsoftmax_gelu_kernel[(M,)](
            x, y, N, BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
