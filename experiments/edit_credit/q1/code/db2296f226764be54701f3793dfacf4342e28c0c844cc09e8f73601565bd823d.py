import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_kernel(X1, X2, OUT,
                  B, D1, D2,
                  BLOCK_R: tl.constexpr, BLOCK_B: tl.constexpr):
    # OUT[r, b] = cat[b, r];  cat = torch.cat((x1, x2), dim=1); result = cat.t()
    # r in [0, D1+D2): if r < D1 -> x1[b, r] else x2[b, r - D1]
    pid_r = tl.program_id(0)
    pid_b = tl.program_id(1)

    r0 = pid_r * BLOCK_R
    b0 = pid_b * BLOCK_B

    r_off = r0 + tl.arange(0, BLOCK_R)   # OUT row index (cat col)
    b_off = b0 + tl.arange(0, BLOCK_B)   # OUT col index (batch)

    total = D1 + D2
    r_mask = r_off < total
    b_mask = b_off < B

    in_x1 = r_off < D1
    # source col within each operand (clamped to avoid OOB pointer math)
    c1 = tl.where(in_x1, r_off, 0)
    c2 = tl.where(in_x1, 0, r_off - D1)

    # OUT tile shape (BLOCK_R, BLOCK_B); element [i, j] reads source row b_off[j], col r_off[i]
    # x1[b, c] -> X1 + b*D1 + c ; x2[b, c] -> X2 + b*D2 + c
    p1 = X1 + b_off[None, :] * D1 + c1[:, None]
    p2 = X2 + b_off[None, :] * D2 + c2[:, None]

    m1 = r_mask[:, None] & b_mask[None, :] & in_x1[:, None]
    m2 = r_mask[:, None] & b_mask[None, :] & (~in_x1)[:, None]

    v1 = tl.load(p1, mask=m1, other=0.0)
    v2 = tl.load(p2, mask=m2, other=0.0)

    # arithmetic select: sel1 + sel2 == 1 exactly, one term always zero
    sel1 = tl.where(in_x1, 1.0, 0.0)[:, None]
    sel2 = tl.where(in_x1, 0.0, 1.0)[:, None]
    val = v1 * sel1 + v2 * sel2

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
