import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(X, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # X is [batch, N, N], each program handles one batch element
    b = pid
    rows = tl.arange(0, BLOCK)
    cols = tl.arange(0, BLOCK)
    mask = (rows < N) & (cols < N)
    ptrs = X + b * N * N + rows[:, None] * N + cols[None, :]
    vals = tl.load(ptrs, mask=mask, other=0)
    sign_val = tl.where(vals > 0, 1, tl.where(vals < 0, -1, 0))
    result = tl.where(rows[:, None] >= cols[None, :], sign_val, 0)
    out_ptrs = OUT + b * N * N + rows[:, None] * N + cols[None, :]
    tl.store(out_ptrs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        batch = x.shape[0]
        n = x.shape[1]
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(n)
        if BLOCK < 16:
            BLOCK = 16
        _tril_sign_kernel[(batch,)](x, out, n, BLOCK=BLOCK)
        return out
