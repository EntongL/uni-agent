import torch
import torch.nn as nn
import triton
import triton.language as tl


# Harness facts established empirically (triton 3.5):
#   * tl.arange(0, T) with a *runtime* upper bound compiles fine (compiled=True
#     even when a later grid-axis error aborted the build).
#   * tl.program_id(axis) only supports axis in {0,1,2}; a 4th grid axis is a
#     hard error.
# So: no tl.constexpr annotations, no 3-D roll grid.  The roll kernel is a flat
# 1-D grid (pid -> (n,h,w) via div/mod); the arange channel vector is legal.
#
# ---------------------------------------------------------------------------
# Circular 3-D roll of the leading dims (0,1,2) of a [N, C, H, W, T] tensor
# into a fresh contiguous buffer y of the same shape:
#   y[n, c, h, w, t] = x[(n-s)%N, c, (h-s)%H, (w-s)%W, t]
#   grid = (N*H*W,); each program moves the contiguous T-vector for its
#   (n, h, w) across every channel c in [0, C).
# ---------------------------------------------------------------------------
@triton.jit
def _roll3d(x, y, s, N, C, H, W, T):
    pid = tl.program_id(0)
    n = pid // (H * W)
    hw = pid % (H * W)
    h = hw // W
    w = hw % W
    c = tl.arange(0, C)
    t = tl.arange(0, T)
    ns = (n - s) % N
    hs = (h - s) % H
    ws = (w - s) % W
    so = (((ns * C + c) * H + hs) * W + ws) * T + t
    do = (((n * C + c) * H + h) * W + w) * T + t
    tl.store(y + do, tl.load(x + so))


# ---------------------------------------------------------------------------
# Running mean / variance over the spatial (h,w,t) positions for one
# (batch, channel).  grid = (N, C); scans H*W*T positions (T contiguous).
# Accumulates in fp32 regardless of the storage dtype.
# ---------------------------------------------------------------------------
@triton.jit
def _bn_stats(x, msum, vsum, N, C, H, W, T):
    n = tl.program_id(0)
    c = tl.program_id(1)
    t = tl.arange(0, T)
    ntot = H * W * T
    ssum = tl.zeros((T,), tl.float32)
    sqsum = tl.zeros((T,), tl.float32)
    for h in range(H):
        for w in range(W):
            off = n * (C * H * W) + c * (H * W) + h * (W * T) + w * T + t
            v = tl.load(x + off).to(tl.float32)
            ssum += v
            sqsum += v * v
    msum[n * C + c] = tl.sum(ssum)
    vsum[n * C + c] = tl.sum(sqsum) - (tl.sum(ssum) * tl.sum(ssum)) / ntot


# ---------------------------------------------------------------------------
# Normalise one (batch, channel) with its running mean/var + affine weight/bias
# (in-place on x).  grid = (N, C); scans H*W*T positions.
# ---------------------------------------------------------------------------
@triton.jit
def _bn_norm(x, msum, vsum, weight, bias, eps, N, C, H, W, T):
    n = tl.program_id(0)
    c = tl.program_id(1)
    t = tl.arange(0, T)
    ntot = H * W * T
    mean = tl.load(msum + n * C + c) / ntot
    var = tl.load(vsum + n * C + c) / ntot
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight + c)
    biasv = tl.load(bias + c)
    for h in range(H):
        for w2 in range(W):
            off = n * (C * H * W) + c * (H * W) + h * (W * T) + w2 * T + t
            v = tl.load(x + off)
            nv = ((v.to(tl.float32) - mean) * rstd * w + biasv).to(x.dtype.element_ty)
            tl.store(x + off, nv)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.num_features = num_features
        self.eps = 1e-5
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W, T = x.shape
        s = self.roll_amount
        dev = x.device
        dt = x.dtype

        # affine parameters must live on the tensor's device/dtype
        w = self.weight.to(device=dev, dtype=dt)
        b = self.bias.to(device=dev, dtype=dt)

        y = torch.empty_like(x)
        _roll3d[(N * H * W,)](x, y, s, N, C, H, W, T)

        msum = torch.empty(N * C, device=dev, dtype=torch.float32)
        vsum = torch.empty(N * C, device=dev, dtype=torch.float32)
        _bn_stats[(N, C)](y, msum, vsum, N, C, H, W, T)

        _bn_norm[(N, C)](y, msum, vsum, w, b, self.eps, N, C, H, W, T)

        return y
