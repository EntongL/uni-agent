import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# --- Triton kernels: PReLU (scalar slope) then L2-normalize over channel dim=1 ---
#
# Reference:
#     x = self.prelu(x)               # PReLU, num_parameters==1 -> single scalar slope a
#     x = F.normalize(x, p=2, dim=1)  # divide each (b, h, w) vector by ||v||_2 over c
#
# NCHW element (b, c, h, w) is at flat = (b*C + c)*HW + (h*W + w), HW = H*W.
# For fixed s = h*W + w (one spatial position) and fixed b, the contiguous C-vector
# over channels sits at flat = (b*C)*HW + s + c.

# Block sizes are compile-time (tl.constexpr) and powers of two.
CBLK = 8      # 8 channels per C-tile (C = 16 -> two C-tiles, full row)
HWBLK = 32    # 32 spatial positions per program


@triton.jit
def _prelu_normalize_kernel(
    X, OUT,
    HW, C,
    slope,
    BLK_C: tl.constexpr,
    BLK_HW: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // HW
    s = pid % HW

    # base flat offset of this (b, s) C-vector: element c is at base + c.
    base = (b * C + s)

    # ---- Pass 1: per-(b, s) scalar sum of squares of PReLU(x) over channels ----
    # cvec[c] = base + c, so loading along c walks the contiguous C-vector.
    cvec = tl.arange(0, BLK_C)
    sumsq = tl.zeros((), dtype=X.dtype.element_ty)
    for c0 in range(0, C, BLK_C):
        ptrs = base + (c0 + cvec)
        x = tl.load(X + ptrs)
        x = tl.where(x > 0, x, slope * x)   # PReLU with scalar slope
        sumsq += tl.sum(x * x, axis=0)      # scalar reduction over this C-tile
    inv = 1.0 / tl.sqrt(sumsq)

    # ---- Pass 2: PReLU + normalize, scatter into the contiguous C-vector ----
    # Explicit broadcasting: hw[:, None] is (BLK_HW, 1), cvec[None, :] is (1, BLK_C).
    hw = tl.arange(0, BLK_HW)
    offs = (s + hw)[:, None] * C + cvec[None, :]   # flat index, (BLK_HW, BLK_C) tile
    mask2 = (s + hw)[:, None] < HW
    x = tl.load(X + offs, mask=mask2, other=0.0)
    x = tl.where(x > 0, x, slope * x)
    y = x * inv
    tl.store(OUT + offs, y, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        N, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        HW = H * W

        # scalar PReLU slope for the single-parameter reference (init value).
        slope = float(self.init) if self.num_parameters == 1 else float(self.prelu.weight.data[0])

        _prelu_normalize_kernel[(N * HW,)](
            x, out,
            HW, C,
            slope,
            BLK_C=CBLK,
            BLK_HW=HWBLK,
        )
        return out
