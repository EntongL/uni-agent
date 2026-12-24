import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(x_ptr, idx_ptr, out_ptr,
                        N, C, W, M,
                        BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr):
    # grid: (B, ceil(C / BLOCK_C), ceil(M / BLOCK_M))
    b = tl.program_id(0)
    c_block = tl.program_id(1)
    m_block = tl.program_id(2)
    c_off = (c_block * BLOCK_C + tl.arange(0, BLOCK_C))[:, None, None]
    c_mask = (c_block * BLOCK_C + tl.arange(0, BLOCK_C)) < C
    m_off = (m_block * BLOCK_M + tl.arange(0, BLOCK_M))[None, :, None]
    m_mask = (m_block * BLOCK_M + tl.arange(0, BLOCK_M)) < M
    w_off = tl.arange(0, BLOCK_W)[None, None, :]
    w_mask = (tl.arange(0, BLOCK_W) < W)[None, None, :]
    mask = c_mask & m_mask & w_mask
    # indices layout: (B, M, C, W) -> idx[b, m, c, w]
    # offset: b*(M*C*W) + m*(C*W) + c*W + w
    idx = tl.load(idx_ptr + b * (M * C * W) + m_off * (C * W) + c_off * W + w_off,
                  mask=mask, other=0)
    # x layout: (B, N, C, W) -> x[b, idx, c, w]
    # offset: b*(N*C*W) + idx*(C*W) + c*W + w
    val = tl.load(x_ptr + b * (N * C * W) + idx * (C * W) + c_off * W + w_off,
                  mask=mask, other=0)
    result = val * 2.0
    # out layout same as indices: (B, M, C, W)
    tl.store(out_ptr + b * (M * C * W) + m_off * (C * W) + c_off * W + w_off, result,
             mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        out = torch.empty_like(indices, dtype=x.dtype)
        B, N, C, W = self.input_shape
        M = self.index_shape[1]
        BLOCK_M = 10
        BLOCK_C = 32
        BLOCK_W = 32
        grid_0 = B
        grid_1 = (C + BLOCK_C - 1) // BLOCK_C
        grid_2 = (M + BLOCK_M - 1) // BLOCK_M
        _mul_gather_kernel[(grid_0, grid_1, grid_2)](
            x, indices, out,
            N, C, W, M,
            BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, BLOCK_W=BLOCK_W,
        )
        return out
