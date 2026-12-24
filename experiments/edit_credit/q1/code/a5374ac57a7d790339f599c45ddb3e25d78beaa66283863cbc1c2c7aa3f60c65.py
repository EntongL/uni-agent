import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused roll + BatchNorm3d as a pure Triton affine pass over the input.
#
# BatchNorm3d input layout is (B, C, H, W, D).  A torch.roll of +s along the
# batch/spatial dims (0,1,2) is a pure index gather, so it is folded into the
# elementwise index math instead of materialising the rolled tensor.
#
# BatchNorm is affine per channel:  y[c] = scale_c * x[c] + shift_c  with
#     scale_c = 1 / std_c
#     shift_c = -(rmean_c / std_c) + w_c * rstd_c + bias_c
# The affine is a batch-invariant map applied identically to every (b,h,w,d)
# element, so folding roll into the flat gather/store index preserves it
# exactly.  All heavy work (roll + affine over B*C*H*W*D) stays in Triton; the
# per-channel constants are O(C).
#
# One program per output channel c (C programs, 64 here), never min()ed and far
# below the 65535 coreDim launch limit.
@triton.jit
def _rollbn_kernel(
    x,
    y,
    scale,
    shift,
    scal,
    C: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    c = tl.program_id(0)
    # runtime scalars (int64) from a 0-dim buffer: H, W, D, BHWDC, sB, sH, sW
    H = tl.load(scal + 0)
    W = tl.load(scal + 1)
    D = tl.load(scal + 2)
    BHWDC = tl.load(scal + 3)
    sB = tl.load(scal + 4)
    sH = tl.load(scal + 5)
    sW = tl.load(scal + 6)

    HWDC = H * W * D
    base = c * BHWDC
    offs = tl.arange(0, BLOCK_T)
    scale_v = tl.load(scale + c)
    shift_v = tl.load(shift + c)
    for t in tl.range(0, BHWDC // BLOCK_T):
        rem = t * BLOCK_T + offs          # spatial index in [0, BHWDC)
        bnd = rem // HWDC
        hw = rem - bnd * HWDC
        d = hw % D
        hw2 = hw // D
        w = hw2 % W
        h = hw2 // W
        # roll by +s on dims (0,1,2): dest (b+s, h+s, w+s, d, c) % size
        dst = ((((bnd + sB) * C + c) * H + (h + sH)) * W + (w + sW)) * D + d
        xv = tl.load(x + dst)
        tl.store(y + base + rem, xv * scale_v + shift_v)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W, D = x.shape
        BHWDC = H * W * D
        sB = self.roll_amount % B
        sH = self.roll_amount % H
        sW = self.roll_amount % W
        eps = self.batchnorm.eps
        bn = self.batchnorm

        rmean = bn.running_mean
        rstd = bn.running_std
        var = rstd * rstd - eps
        std = torch.sqrt(var)

        scale = (1.0 / std).to(x.dtype)
        shift = (-rmean * rstd + bn.weight * rstd + bn.bias).to(x.dtype)

        scal = torch.tensor(
            [H, W, D, BHWDC, sB, sH, sW], dtype=torch.int64, device=x.device
        )

        y = torch.empty_like(x)
        BT = 1024
        _rollbn_kernel[(C,)](
            x, y, scale, shift, scal,
            C=C, BLOCK_T=BT,
            num_warps=1,
        )
        return y
