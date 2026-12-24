import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_kernel(X, Bias, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n
    row_start = pid_m * BLOCK_M
    col_start = pid_n * BLOCK_N
    rows = row_start + tl.arange(0, BLOCK_M)
    cols = col_start + tl.arange(0, BLOCK_N)
    mask_m = rows < M
    mask_n = cols < N
    mask = mask_m[:, None] & mask_n[None, :]
    x = tl.load(X + rows[:, None] * N + cols[None, :], mask=mask, other=0)
    b = tl.load(Bias + cols, mask=mask_n, other=0)
    y = x + b[None, :]
    alpha = 1.0507009873554804934193349852946
    scale = 1.6732632423543772848170429916717
    out = tl.where(y > 0, y, alpha * (tl.exp(y) - 1))
    out = scale * out
    tl.store(Out + rows[:, None] * N + cols[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.add_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        m, n = x.shape
        BLOCK_M = triton.next_power_of_2(m)
        BLOCK_N = triton.next_power_of_2(n)
        grid = (triton.cdiv(m, BLOCK_M) * triton.cdiv(n, BLOCK_N),)
        _selu_kernel[grid](x, self.add_bias, out, m, n, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
