import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_add_kernel(x_ptr, out_ptr, addition_value, M, N,
                      BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    mask = (rows < M)[:, None] & (cols < N)[None, :]
    vals = tl.load(x_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0.0)
    vals = vals + addition_value
    # keep upper triangle (row <= col), zero elsewhere
    result = tl.where(rows[:, None] <= cols[None, :], vals, 0.0)
    tl.store(out_ptr + rows[:, None] * N + cols[None, :], result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, addition_value):
        super().__init__()
        self.addition_value = addition_value

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BM = 32
        BN = 32
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN)
        _triu_add_kernel[grid](x, out, self.addition_value, M, N,
                               BM=BM, BN=BN)
        return out
