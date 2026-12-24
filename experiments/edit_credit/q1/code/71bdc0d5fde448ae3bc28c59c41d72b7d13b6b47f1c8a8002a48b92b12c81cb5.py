import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_pad_kernel(x_ptr, out_ptr, M, N, out_n, pad_left, pad_right,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m < M
    n_mask = n < N
    x = tl.load(x_ptr + m[:, None] * N + n[None, :],
                mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    x = tl.where(n[None, :] <= m[:, None], x, 0.0)
    out_col = n + pad_left
    out_mask = m_mask[:, None] & (out_col[None, :] >= 0) & (out_col[None, :] < out_n)
    tl.store(out_ptr + m[:, None] * out_n + out_col[None, :], x,
             mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, pad_width):
        super().__init__()
        self.pad_left = pad_width[0]
        self.pad_right = pad_width[1]

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out_n = N + self.pad_left + self.pad_right
        out = torch.empty((M, out_n), dtype=x.dtype, device=x.device)
        out.zero_()
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _tril_pad_kernel[grid](
            x, out, M, N, out_n, self.pad_left, self.pad_right,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
