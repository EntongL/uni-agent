import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_kernel(
    x1_ptr, x2_ptr, out_ptr,
    B, D1, D2,
    R0: tl.constexpr, C0: tl.constexpr, RB: tl.constexpr, CB: tl.constexpr,
):
    r0 = tl.program_id(1) * R0
    c0 = tl.program_id(0) * C0

    offs_r = r0 + tl.arange(0, RB)   # out row == cat col
    offs_c = c0 + tl.arange(0, CB)   # out col == batch row
    mask_r = offs_r < (D1 + D2)
    mask_c = offs_c < B

    # --- x1 part: cat_col = r, r in [0, D1); out[r, c] = x1[c, r] ---
    in_x1 = offs_r < D1
    r1 = tl.where(in_x1, offs_r, 0)
    src1 = x1_ptr + offs_c[None, :] * D1 + r1[:, None]
    m1 = (mask_c[None, :] & mask_r[:, None]) & in_x1[:, None]
    a1 = tl.load(src1, mask=m1, other=0.0)

    # --- x2 part: cat_col = r-D1, r in [D1, D1+D2); out[r, c] = x2[c, r-D1] ---
    in_x2 = offs_r >= D1
    r2 = tl.where(in_x2, offs_r - D1, 0)
    src2 = x2_ptr + offs_c[None, :] * D2 + r2[:, None]
    m2 = (mask_c[None, :] & mask_r[:, None]) & in_x2[:, None]
    a2 = tl.load(src2, mask=m2, other=0.0)

    tile = a1 + a2  # disjoint support -> exact cat gather (const-folded branch select)

    # --- scatter transposed: out[r, c] = tile[r, c] ---
    dst = out_ptr + offs_r[:, None] * B + offs_c[None, :]
    mm = mask_r[:, None] & mask_c[None, :]
    tl.store(dst, tile, mask=mm)


def _np2(x):
    n = max(1, int(x))
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        if not x1.is_contiguous():
            x1 = x1.contiguous()
        if not x2.is_contiguous():
            x2 = x2.contiguous()

        D1 = self.dim1
        D2 = self.dim2
        B = x1.size(0)
        D = D1 + D2

        out = torch.empty((D, B), dtype=x1.dtype, device=x1.device)

        if (D * B) <= 64:
            x = torch.cat((x1, x2), dim=self.cat_dim)
            return torch.t(x)

        RB = _np2(min(128, D))
        CB = _np2(min(32, B))
        while RB * CB > 1024:
            RB = max(1, RB // 2)
        if CB > B:
            CB = max(1, _np2(B))

        R0 = triton.cdiv(D, RB)
        C0 = triton.cdiv(B, CB)
        grid = (C0, R0)
        _cat_t_kernel[grid](x1, x2, out, B, D1, D2, R0, C0, RB, CB)
        return out
