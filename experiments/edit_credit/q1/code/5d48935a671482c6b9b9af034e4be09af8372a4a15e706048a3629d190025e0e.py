import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_triu_kernel(x_ptr, out_ptr, B, M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = rm < M
    n_mask = rn < N
    mask = m_mask[:, None] & n_mask[None, :]

    base = x_ptr + pid_b * M * N + rm[:, None] * N + rn[None, :]
    val = tl.load(base, mask=mask, other=0.0)

    # acos(x) = atan2(sqrt(1 - x^2), x)  for x in [-1, 1]
    x_clamped = tl.maximum(tl.minimum(val, 1.0), -1.0)
    one_minus_x2 = 1.0 - x_clamped * x_clamped
    sqrt_part = tl.sqrt(tl.maximum(one_minus_x2, 0.0))
    val = tl.math.atan2(sqrt_part, x_clamped)

    # triu over last two dims: keep where column index >= row index, else 0
    keep = rn[None, :] >= rm[:, None]
    val = tl.where(keep, val, 0.0)

    tl.store(base, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        B, M, N = x.shape[0], x.shape[1], x.shape[2]
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (B, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _acos_triu_kernel[grid](x, out, B, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
