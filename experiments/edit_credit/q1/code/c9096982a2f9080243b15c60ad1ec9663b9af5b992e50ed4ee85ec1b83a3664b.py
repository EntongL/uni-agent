import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(x_ptr, idx_ptr, out_ptr,
                        N, C, W, S,
                        BLOCK: tl.constexpr):
    # grid over (batch, s, w) ; each program handles a chunk of the gather dim
    b = tl.program_id(0)
    s = tl.program_id(1)
    w = tl.program_id(2)
    # output element index within (b, :, s, w) plane
    # gather_dim = 1, so we gather along axis 1 (size N)
    # indices shape: (B, M, S, W) where M is the output size along dim 1
    # We process one output element (m) per program to keep it simple,
    # but that's too many programs. Instead process a block of m values.
    m_block = tl.program_id(3)
    m_off = m_block * BLOCK + tl.arange(0, BLOCK)
    m_mask = m_off < S  # placeholder; actual M passed separately
    # load indices for this (b, m_off, s, w)
    # idx layout: (B, M, S, W)
    idx = tl.load(idx_ptr + (b * S * W) + (m_off * W) + (s * 1) + w,
                  mask=m_mask, other=0)
    # x layout: (B, N, C, W)  -> gather along dim 1 (N)
    # x[b, idx, s, w]  where s indexes C dim, w indexes W dim
    # x offset: b * (N*C*W) + idx * (C*W) + s * W + w
    val = tl.load(x_ptr + (b * N * C * W) + idx * (C * W) + (s * W) + w,
                  mask=m_mask, other=0)
    result = val * 2.0
    # out layout same as indices: (B, M, S, W)
    tl.store(out_ptr + (b * S * W) + (m_off * W) + (s * 1) + w, result,
             mask=m_mask)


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
        # grid: (B, C, W, ceil(M / BLOCK))
        BLOCK = 8
        grid = (B, C, W, (M + BLOCK - 1) // BLOCK)
        _mul_gather_kernel[(grid,)](
            x, indices, out,
            N, C, W, M,
            BLOCK=BLOCK,
        )
        return out
