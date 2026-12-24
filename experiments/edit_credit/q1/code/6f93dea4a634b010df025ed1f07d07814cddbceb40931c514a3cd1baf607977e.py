import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_logsoftmax_gelu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # One program per row. X and Y are flat views; row r occupies [r*N, (r+1)*N).
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))

    # LogSoftmax along the row.
    x_max = tl.max(tl.maximum(x, float('-inf')), 0)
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
        # Support both a list/tuple of per-row 1-D tensors and a single 2-D tensor.
        if isinstance(x, (list, tuple)):
            rows = [t.contiguous().view(-1) for t in x]
            M = len(rows)
            N = rows[0].numel()
            xf = torch.ops.aten.cat(rows)
            yf = torch.ops.aten.empty_like(xf)
            _row_logsoftmax_gelu_kernel[(M,)](xf, yf, N, BLOCK_SIZE=triton.next_power_of_2(N))
            return [yf[i * N:(i + 1) * N] for i in range(M)]

        x = x.contiguous()
        M, N = x.shape
        y = torch.ops.aten.empty_like(x)
        _row_logsoftmax_gelu_kernel[(M,)](x, y, N, BLOCK_SIZE=triton.next_power_of_2(N))
        return y
