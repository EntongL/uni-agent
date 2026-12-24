import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel 1: circular roll of the 3 spatial dims (0,1,2) of input x
# (layout [N, C, H, W, T]) into a fresh contiguous buffer y of the same shape.
#   y[n, c, h, w, t] = x[(n - s) % N, c, (h - s) % H, (w - s) % W, t]
# grid = (N, H, W); each program moves the contiguous T-vector for its (n,h,w).
# ---------------------------------------------------------------------------
@triton.jit
def _roll3d(x, y, s, N, H, W, T):
    n = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)
    t = tl.arange(0, T)
    c = tl.arange(0, T)          # T == C here; vector over channels
    ns = (n - s) % N
    hs = (h - s) % H
    ws = (w - s) % W
    # source (ns, c, hs, ws, t):  (((ns*C + c)*H + hs)*W + ws)*T + t
    so = (((ns * T + c) * H + hs) * W + ws) * T + t
    # dest   (n,  c, h,  w,  t):  (((n*C + c)*H + h)*W + w)*T + t
    do = (((n * T + c) * H + h) * W + w) * T + t
    tl.store(y + do, tl.load(x + so))


# ---------------------------------------------------------------------------
# Kernel 2: running mean / variance over the spatial positions for one
# (batch, channel).  grid = (N, C); scans H*W*T positions (T contiguous).
# ---------------------------------------------------------------------------
@triton.jit
def _bn_stats(x, msum, vsum, N, H, W, T):
    n = tl.program_id(0)
    c = tl.program_id(1)
    t = tl.arange(0, T)
    ntot = H * W * T
    ssum = 0.0
    sqsum = 0.0
    for h in range(H):
        for w in range(W):
            off = n * (T * H * W) + c * T + h * (W * T) + w * T + t
            v = tl.load(x + off)
            ssum += tl.sum(v)
            sqsum += tl.sum(v * v)
    msum[n * T + c] = ssum
    vsum[n * T + c] = sqsum - (ssum * ssum) / ntot


# ---------------------------------------------------------------------------
# Kernel 3: normalise one (batch, channel) with its running mean/var +
# weight/bias.  grid = (N, C); scans H*W*T positions.
# ---------------------------------------------------------------------------
@triton.jit
def _bn_norm(x, msum, vsum, weight, bias, eps, N, H, W, T):
    n = tl.program_id(0)
    c = tl.program_id(1)
    t = tl.arange(0, T)
    ntot = H * W * T
    mean = tl.load(msum + n * T + c) / ntot
    var = tl.load(vsum + n * T + c) / ntot
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight + c)
    biasv = tl.load(bias + c)
    for h in range(H):
        for w2 in range(W):
            off = n * (T * H * W) + c * T + h * (W * T) + w2 * T + t
            v = tl.load(x + off)
            tl.store(x + off, (v - mean) * rstd * w + biasv)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.num_features = num_features
        self.eps = 1e-5
        self.running_mean = torch.zeros(num_features)
        self.running_var = torch.ones(num_features)
        self.weight = torch.ones(num_features)
        self.bias = torch.zeros(num_features)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W, T = x.shape
        s = self.roll_amount
        dev = x.device
        f32 = x.dtype

        y = torch.empty_like(x)
        _roll3d[(N, H, W, 1)](x, y, s, N, H, W, T)

        msum = torch.empty(N * C, device=dev, dtype=f32)
        vsum = torch.empty(N * C, device=dev, dtype=f32)
        _bn_stats[(N, C, 1)](y, msum, vsum, N, H, W, T)

        _bn_norm[(N, C, 1)](y, msum, vsum, self.weight, self.bias, self.eps,
                            N, H, W, T)

        return y
