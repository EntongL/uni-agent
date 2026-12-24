import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_kernel(X1, X2, OUT,
                  B, D1, D2,
                  BLOCK_R: tl.constexpr, BLOCK_B: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_b = tl.program_id(1)

    r0 = pid_r * BLOCK_R
    b0 = pid_b * BLOCK_B

    r_off = r0 + tl.arange(0, BLOCK_R)
    b_off = b0 + tl.arange(0, BLOCK_B)

    r_mask = r_off < (D1 + D2)
    b_mask = b_off < B

    # source index within x1 (if r < D1) else within x2
    in_x1 = r_off < D1
    r1 = tl.where(in_x1, r_off, 0)
    r2 = tl.where(in_x1, 0, r_off - D1)

    # x1[b, r] -> X1 + b*D1 + r
    ptr1 = X1 + b_off[:, None] * D1 + r1[None, :]
    # x2[b, r] -> X2 + b*D2 + r
    ptr2 = X2 + b_off[:, None] * D2 + r2[None, :]

    m1 = (b_mask[:, None] & (r1[None, :] < D1) & in_x1[None, :])
    m2 = (b_mask[:, None] & (r2[None, :] < D2) & (~in_x1)[None, :])

    v1 = tl.load(ptr1, mask=m1, other=0.0)
    v2 = tl.load(ptr2, mask=m2, other=0.0)
    val = v1 + v2

    # out[r, b] -> OUT + r*B + b
    optr = OUT + r_off[:, None] * B + b_off[None, :]
    tl.store(optr, val, mask=(r_mask[:, None] & b_mask[None, :]))


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        B, D1 = x1.shape
        D2 = x2.shape[1]
        total = D1 + D2
        out = torch.empty((total, B), device=x1.device, dtype=x1.dtype)

        BLOCK_R = 32
        BLOCK_B = 32
        grid = (triton.cdiv(total, BLOCK_R), triton.cdiv(B, BLOCK_B))
        _cat_t_kernel[grid](x1, x2, out, B, D1, D2,
                           BLOCK_R=BLOCK_R, BLOCK_B=BLOCK_B)
        return out
