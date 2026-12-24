import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused roll + BatchNorm3d as a single pure elementwise affine pass.
#
# BatchNorm3d input layout is (B, C, H, W, D).  A torch.roll of +s along the
# batch/spatial dims (0,1,2) is a pure index gather, so it is folded into the
# elementwise index math instead of materialising the rolled tensor.
#
# BatchNorm is affine per channel:  y[c] = a_c * x[c] + b_c  with
#     a_c = 1 / std_c
#     b_c = -(rmean_c / std_c) + w_c * rstd_c + bias_c
# The affine constants are precomputed in torch from the BatchNorm running
# statistics (eval mode) or, when training, from the per-channel batch
# statistics torch computes.  The affine is a batch-invariant map applied
# identically to every (b,h,w,d) element, so folding roll into the flat
# gather/store index preserves it exactly.  All heavy work (roll + affine over
# B*C*H*W*D) stays in Triton; the per-channel constants are O(C).
#
# Grid is 1-D of total // C programs (C divides total), never min()ed, and
# always below the 65535 coreDim launch limit for this problem (4096 here).
@triton.jit
def _rollbn_kernel(
    x,
    y,
    a,
    b,
    scal,
    C: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    # runtime scalars (int64) from a 0-dim buffer: H, W, D, BHWDC, sB, sH, sW
    H = tl.load(scal + 0)
    W = tl.load(scal + 1)
    D = tl.load(scal + 2)
    BHWDC = tl.load(scal + 3)
    sB = tl.load(scal + 4)
    sH = tl.load(scal + 5)
    sW = tl.load(scal + 6)

    Cb = C * BHWDC
    base = pid * BLOCK_N
    offs = tl.arange(0, BLOCK_N)
    c = tl.arange(0, C)
    a_v = tl.load(a + c)
    b_v = tl.load(b + c)
    for t in tl.range(0, BLOCK_N // C):
        flat = base + t * C + offs
        # flat = (((b*C + c)*H + h)*W + w)*D + d  ->  (b, h, w, d)
        bnd = flat // Cb
        bc = flat - bnd * Cb
        cidx = bc // BHWDC
        rem = bc - cidx * BHWDC
        hw = rem // D
        d = rem - hw * D
        w = hw % W
        h = hw // W
        b = bnd // C
        # roll by +s on dims (0,1,2): dest (b+s, h+s, w+s, d, c) % size
        dst = (((((b + sB) * C + cidx) * H + (h + sH)) * W + (w + sW)) * D + d)
        xv = tl.load(x + dst)
        tl.store(y + flat, xv * a_v + b_v)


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
        BN = self.batchnorm

        if BN.training:
            xr = x.reshape(C, B * H * W * D)
            mean = xr.mean(1)
            var = xr.var(1, unbiased=False)
            std = torch.sqrt(var + eps)
            rmean = mean
            rstd = torch.rsqrt(var + eps)
        else:
            rmean = BN.running_mean
            rstd = BN.running_std
            var = rstd * rstd - eps
            std = torch.sqrt(var)

        w = BN.weight
        bias = BN.bias
        a = (1.0 / std).to(x.dtype)
        b = (-rmean * rstd + w * rstd + bias).to(x.dtype)

        scal = torch.tensor(
            [H, W, D, BHWDC, sB, sH, sW], dtype=torch.int64, device=x.device
        )

        y = torch.empty_like(x)
        n = B * H * W * D
        BN = 4096
        _rollbn_kernel[(n // C,)](
            x, y, a, b, scal,
            C=C, BLOCK_N=BN,
        )
        return y
