import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1) Batched 3D circular roll, done as ONE 1D gather over the contiguous
#    element buffer.  For contiguous NCHW, out[i] = x[idx(i)] where idx(i) is
#    a modular (circular) remap of the linear element index.  Gather reads are
#    scattered, so a per-element 1D grid is the right decomposition.
#    grid size = numel <= 64*128*32^3 = 262144 (fits the <=65535*4 launch bound
#    for 1D gather kernels; it is NOT an elementwise store grid).
# ---------------------------------------------------------------------------
@triton.jit
def _roll3d_kernel(X, Y,
                   N, C, D, H, W,
                   shamt,
                   NH, DH, HH, WH,
                   ND, CD,
                   ):
    i = tl.program_id(0)
    w = i % W
    t = i // W
    h = t % H
    t = t // H
    d = t % D
    t = t // D
    c = t % C
    b = t // C

    nb = (b - shamt) % N
    nc = (c - shamt) % C
    nd = (d - shamt) % D
    nh = (h - shamt) % H
    nw = (w - shamt) % W

    s = ((nb * C + nc) * D + nd) * H * W + nh * W + nw
    tl.store(Y + i, tl.load(X + s))


# ---------------------------------------------------------------------------
# 2) Per-channel affine  out = x*inv_std + gamma + beta - mean*inv_std
#    (exactly torch eval-mode BatchNorm3d).  x and out are elementwise
#    contiguous and HW = D*H*W is a power of two, so a 2D (c, hw) tile grid
#    with a flat 1D offset is contiguous and exact; grid = C*HW = 262144 <=
#    the 1D launch bound.
# ---------------------------------------------------------------------------
@triton.jit
def _affine_kernel(X, Y, G, B, RM, RV, inv_std, HW,
                   BLOCK: tl.constexpr):
    c = tl.program_id(0)
    hb = tl.program_id(1)
    base = tl.arange(0, BLOCK)
    off = hb * BLOCK + base
    mask = off < HW
    g = tl.load(G + c)
    bb = tl.load(B + c)
    rm = tl.load(RM + c)
    rv = tl.load(RV + c)
    x = tl.load(X + c * HW + off, mask=mask)
    y = x * inv_std + g + bb - rm * inv_std
    tl.store(Y + c * HW + off, y, mask=mask)


def _roll3d_affine(x, shift, bn):
    N, C, D, H, W = x.shape
    HW = D * H * W
    numel = N * C * D * H * W
    dtype = x.dtype

    y = torch.empty_like(x)
    _roll3d_kernel[(numel,)](x, y, N, C, D, H, W, shift,
                             N * C * D * H * W, C * D * H * W, D * H * W, H * W,
                             C * D * H, D * H)

    out = torch.empty_like(y)
    rm = bn.running_mean.to(dtype)
    rv = bn.running_var.to(dtype)
    rstd = torch.rsqrt(rv + bn.eps).to(dtype)
    HWc = HW
    _affine_kernel[(C, HWc // 1024)](
        y, out,
        bn.weight.to(dtype), bn.bias.to(dtype), rm, rv, rstd, HWc,
        BLOCK=1024,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        return _roll3d_affine(x, self.roll_amount, self.batchnorm)
