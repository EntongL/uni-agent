import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(X, OUT, M, N, ROWS: tl.constexpr, COLS: tl.constexpr):
    pid = tl.program_id(0)
    n_row = tl.cdiv(M, ROWS)
    r0 = (pid // n_row) * ROWS
    c0 = (pid % n_row) * COLS
    rows = r0 + tl.arange(0, ROWS)
    cols = c0 + tl.arange(0, COLS)
    rm = rows[:, None] < M
    cm = cols[None, :] < N
    base = rows[:, None] * M + cols[None, :]
    mask = rm & cm
    x = tl.load(X + base, mask=mask, other=0.0)
    # numerically stable logsumexp along the feature axis (axis 1)
    xmax = tl.max(tl.where(mask, x, float("-inf")), axis=1)
    p = tl.exp(x - xmax[:, None])
    s = tl.sum(tl.where(mask, p, 0.0), axis=1)
    lse = xmax + tl.log(s)
    lsm = x - lse[:, None]
    # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    gelu = 0.5 * lsm * (1.0 + tl.erf(lsm * 0.7071067811865476))
    tl.store(OUT + base, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        xf = x.float()
        M, N = xf.shape
        out = torch.empty_like(xf)
        ROWS = 16
        while ROWS > 1 and M % ROWS != 0:
            ROWS //= 2
        COLS = 1
        while COLS < N:
            COLS *= 2
        grid = (triton.cdiv(M, ROWS) * triton.cdiv(N, COLS),)
        _logsoftmax_gelu_kernel[grid](xf, out, M, N, ROWS=ROWS, COLS=COLS)
        return out.to(x.dtype)
