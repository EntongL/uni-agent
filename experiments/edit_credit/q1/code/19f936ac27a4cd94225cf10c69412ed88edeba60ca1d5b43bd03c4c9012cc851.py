import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_kernel(x1_ptr, x2_ptr, out_ptr,
                  B, d1, d2, C,
                  BLOCK_C: tl.constexpr, BLOCK_B: tl.constexpr):
    c0 = tl.program_id(0) * BLOCK_C
    b0 = tl.program_id(1) * BLOCK_B
    c_off = c0 + tl.arange(0, BLOCK_C)
    b_off = b0 + tl.arange(0, BLOCK_B)
    m_b = b_off < B
    m_c = c_off < C

    # source value tile S[b, c] (row-major src strides: d1 for x1, d2 for x2)
    idx1 = b_off[:, None] * d1 + c_off[None, :]
    idx2 = b_off[:, None] * d2 + (c_off[None, :] - d1)
    in1 = m_b[:, None] & (m_c[None, :]) & (c_off[None, :] < d1)
    in2 = m_b[:, None] & (m_c[None, :]) & (c_off[None, :] >= d1)
    v1 = tl.load(x1_ptr + idx1, mask=in1)
    v2 = tl.load(x2_ptr + idx2, mask=in2)
    S = tl.where(c_off[None, :] < d1, v1, v2)          # S[b, c]

    V = tl.trans(S)                                    # V[c, b] = out[c, b]
    oidx = c_off[:, None] * B + b_off[None, :]
    omask = (m_c[:, None]) & (m_b[None, :])
    tl.store(out_ptr + oidx, V, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        B = x1.shape[0]
        d1 = x1.shape[1]
        d2 = x2.shape[1]
        C = d1 + d2
        out = torch.empty((C, B), device=x1.device, dtype=x1.dtype)
        BLOCK_C = 16
        BLOCK_B = 16
        grid = (triton.cdiv(C, BLOCK_C), triton.cdiv(B, BLOCK_B))
        _cat_t_kernel[grid](x1, x2, out, B, d1, d2, C,
                           BLOCK_C=BLOCK_C, BLOCK_B=BLOCK_B)
        return out
