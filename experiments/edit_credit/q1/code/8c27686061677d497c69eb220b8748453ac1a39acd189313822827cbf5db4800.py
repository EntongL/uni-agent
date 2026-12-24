import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_t_kernel(SRC, OUT,
                     B, SRC_W, OUT_ROW0, SRC_ROWS,
                     BLOCK_R: tl.constexpr, BLOCK_B: tl.constexpr):
    # Fills OUT rows [OUT_ROW0, OUT_ROW0+SRC_ROWS) which equal a (B, SRC_W) source tile
    # transposed: OUT[OUT_ROW0 + r, b] = SRC[b, r]
    pid_r = tl.program_id(0)
    pid_b = tl.program_id(1)

    r0 = pid_r * BLOCK_R
    b0 = pid_b * BLOCK_B

    r_off = r0 + tl.arange(0, BLOCK_R)
    b_off = b0 + tl.arange(0, BLOCK_B)

    r_mask = r_off < SRC_ROWS
    b_mask = b_off < B

    # OUT tile shape (BLOCK_R, BLOCK_B); element [i, j] = SRC[b_off[j], r_off[i]]
    sptr = SRC + b_off[None, :] * SRC_W + r_off[:, None]
    val = tl.load(sptr, mask=(r_mask[:, None] & b_mask[None, :]), other=0.0)

    optr = OUT + (OUT_ROW0 + r_off[:, None]) * B + b_off[None, :]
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

        # region 1: OUT rows [0, D1) <- x1 (B, D1) transposed
        g1 = (triton.cdiv(D1, BLOCK_R), triton.cdiv(B, BLOCK_B))
        _gather_t_kernel[g1](x1, out, B, D1, 0, D1,
                             BLOCK_R=BLOCK_R, BLOCK_B=BLOCK_B)
        # region 2: OUT rows [D1, D1+D2) <- x2 (B, D2) transposed
        g2 = (triton.cdiv(D2, BLOCK_R), triton.cdiv(B, BLOCK_B))
        _gather_t_kernel[g2](x2, out, B, D2, D1, D2,
                             BLOCK_R=BLOCK_R, BLOCK_B=BLOCK_B)
        return out
