import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_kernel(x_ptr, out_ptr, B, C, H, W, M, R,
                         C2: tl.constexpr, S: tl.constexpr):
    """Nearest 2D upsample by integer scale M on (B, C, H, W), then negate.

    One program handles S consecutive output rows.  Each row (b, c, oh) is
    decomposed branch-free from its linear row id, the nearest source row
    ih = oh // M is computed, and a (S, C2) tile of source rows is loaded.
    The (S, S) tile of nearest source columns is gathered along axis 1,
    negated, and written to the M*W valid output columns.  The arange extents
    (S, C2) are compile-time powers of two; the row mask is rows < R where
    R = B*C*M*H, the exact number of contiguous output rows.
    """
    pid = tl.program_id(0)
    base = pid * S
    rows = base + tl.arange(0, S)
    rmask = rows < R

    b = rows // (C * M * H)
    rem = rows - b * (C * M * H)
    c = rem // (M * H)
    oh = rem - c * (M * H)
    ih = oh // M
    colbase = (b * C + c) * (H * W) + ih * W

    src = tl.load(x_ptr + colbase[:, None] + tl.arange(0, C2)[None, :],
                  mask=rmask[:, None], other=0.0)

    ow = tl.arange(0, S)
    iw = ow // M
    iw = tl.minimum(iw, W - 1)
    xv = tl.gather(src, iw[None, :], 1)

    owv = tl.minimum(ow, M * W - 1)
    optr = out_ptr + rows[:, None] * (M * W) + owv[None, :]
    tl.store(optr, -xv, mask=rmask[:, None])


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        if x.dim() != 4:
            raise NotImplementedError("only 4D (B, C, H, W) inputs are supported")
        if self.mode != "nearest":
            raise NotImplementedError("only mode='nearest' is supported")
        B, C, H, W = x.shape
        M = int(self.scale_factor)
        N = M * W
        R = B * C * M * H
        out = torch.empty((B, C, M * H, N), dtype=x.dtype, device=x.device)
        if out.numel() > 0:
            C2 = 1
            while C2 < W:
                C2 *= 2
            S = 16
            grid = (triton.cdiv(R, S),)
            _upsample_neg_kernel[grid](
                x, out, B, C, H, W, M, R, C2=C2, S=S, num_warps=4)
        return out
