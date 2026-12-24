import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_kernel(x1_ptr, x2_ptr, out_ptr,
                  B, D1, D2,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = offs_m < (D1 + D2)
    n_mask = offs_n < B

    use1 = offs_m < D1
    src_idx = tl.where(use1, offs_m, offs_m - D1)

    a1 = src_idx[:, None] * B + offs_n[None, :]
    a2 = src_idx[:, None] * B + offs_n[None, :]

    base = m_mask[:, None] & n_mask[None, :]
    mask1 = base & use1[:, None]
    mask2 = base & (~use1[:, None])

    v1 = tl.load(x1_ptr + a1, mask=mask1, other=0.0)
    v2 = tl.load(x2_ptr + a2, mask=mask2, other=0.0)
    val = tl.where(use1[:, None], v1, v2)

    out_off = offs_m[:, None] * B + offs_n[None, :]
    tl.store(out_ptr + out_off, val, mask=base)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        B, D1 = x1.shape
        D2 = x2.shape[1]
        out = torch.empty((D1 + D2, B), device=x1.device, dtype=x1.dtype)
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(D1 + D2, BLOCK_M), triton.cdiv(B, BLOCK_N))
        _cat_t_kernel[grid](x1, x2, out, B, D1, D2,
                            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
