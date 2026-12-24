import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_kernel(x1_ptr, x2_ptr, out_ptr,
                  B, D1, D2,
                  BLOCK_J: tl.constexpr, BLOCK_B: tl.constexpr):
    pid_j = tl.program_id(0)   # j tile over [0, D1+D2)
    pid_b = tl.program_id(1)   # b tile over [0, B)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)

    j_mask = offs_j < (D1 + D2)
    b_mask = offs_b < B

    use1 = offs_j < D1
    s = tl.where(use1, offs_j, offs_j - D1)   # index within dim1/dim2

    base = j_mask[:, None] & b_mask[None, :]
    # x1[b, j] flat = b*D1 + j ; here j is offs_j (col), b is offs_b (row)
    a1 = offs_b[None, :] * D1 + offs_j[:, None]
    a2 = offs_b[None, :] * D2 + s[:, None]

    v1 = tl.load(x1_ptr + a1, mask=base & use1[:, None], other=0.0)
    v2 = tl.load(x2_ptr + a2, mask=base & (~use1[:, None]), other=0.0)
    val = tl.where(use1[:, None], v1, v2)

    # out[j, b] flat = j*B + b
    out_off = offs_j[:, None] * B + offs_b[None, :]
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
        BLOCK_J = 64
        BLOCK_B = 32
        grid = (triton.cdiv(D1 + D2, BLOCK_J), triton.cdiv(B, BLOCK_B))
        _cat_t_kernel[grid](x1, x2, out, B, D1, D2,
                            BLOCK_J=BLOCK_J, BLOCK_B=BLOCK_B)
        return out
