import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(X, Y, M, N,
                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Single program: load the whole matrix as a 2D tile [BLOCK_M, BLOCK_N].
    # Row reduction is done along axis 1 (the feature axis) only.
    r = tl.arange(0, BLOCK_M)
    c = tl.arange(0, BLOCK_N)
    rmask = r < M
    cmask = c < N
    mask = rmask[:, None] & cmask[None, :]

    x = tl.load(X + r[:, None] * N + c[None, :], mask=mask, other=float('-inf'))

    # Row max along the feature axis (axis 1).
    x_max = tl.max(tl.maximum(x, float('-inf')), axis=1)  # [BLOCK_M]

    # Masked lanes contribute exactly 0 to the per-row exp sum.
    valid = x > float('-inf')
    safe_x = tl.where(valid, x, 0.0)
    exp = tl.where(valid, tl.exp(safe_x - x_max[:, None]), 0.0)
    sum_exp = tl.sum(exp, axis=1)  # [BLOCK_M]

    log_softmax = safe_x - x_max[:, None] - tl.log(sum_exp[:, None])

    # GELU (erf approximation, matches torch default 'none').
    sqrt_half = 0.7071067811865476
    z = sqrt_half * (log_softmax + sqrt_half * log_softmax * log_softmax)
    cdf = 0.5 * (1.0 + tl.erf(z))
    y = log_softmax * cdf

    tl.store(Y + r[:, None] * N + c[None, :], y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.ops.aten.empty(
            x.shape, dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = min(triton.next_power_of_2(M), 64)
        _logsoftmax_gelu_kernel[(1,)](
            x, y, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return y
