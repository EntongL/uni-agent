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

    # base address for this batch's 2D slice
    base = x_ptr + pid_b * M * N + rm[:, None] * N + rn[None, :]
    val = tl.load(base, mask=mask, other=0.0)

    val = tl.math.acos(val)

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
