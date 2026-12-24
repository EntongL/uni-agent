import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_infer_kernel(X, Out, Weight, Bias, eps, N, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # pid over N*H*W rows; each row is W elements (one spatial position per channel)
    # Layout: N, C, H, W. Channel c, spatial (h,w). Row index = (c*H + h)*W + w
    # We process per (n, c, h) row of length W.
    row = pid
    w = row % W
    ch = (row // W) % H
    c = (row // (W * H)) % N
    n = row // (W * H * N)
    # pointer to x[n, c, ch, :]
    base = X + ((n * N + c) * H + ch) * W
    x = tl.load(base + tl.arange(0, BLOCK))
    # batch stats: mean/var over N, H, W for channel c
    # compute via full reduction over the channel slice
    # We'll compute stats in a separate pass using a second kernel; here assume
    # running stats passed. Instead compute on the fly is expensive; use a
    # precomputed mean/var buffer.
    mean = tl.load(Bias + c)  # placeholder; actually pass mean/var
    # This kernel is a placeholder; real impl below.
    y = (x - mean) * tl.rsqrt(0.0 + eps)
    tl.store(Out + ((n * N + c) * H + ch) * W + tl.arange(0, BLOCK), y)


@triton.jit
def _compute_stats_kernel(X, Mean, Var, N, H, W, eps, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    # sum over n, h, w of x and x^2 for channel c
    total = N * H * W
    s = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    # iterate over all elements of channel c
    # channel c slice is strided: element (n,h,w) at ((n*N + c)*H + h)*W + w
    # total elements = N*H*W, stride pattern complex; loop in blocks
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        # map linear idx within channel to (n,h,w)
        w = idx % W
        rem = idx // W
        h = rem % H
        n = rem // H
        addr = ((n * N + c) * H + h) * W + w
        x = tl.load(X + addr)
        s += tl.sum(x)
        sq += tl.sum(x * x)
    mean = s / total
    var = sq / total - mean * mean
    tl.store(Mean + c, mean)
    tl.store(Var + c, var)


@triton.jit
def _norm_and_addcmul_kernel(X, Out, Weight, Bias, Mean, Var, eps, N, H, W, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    w = row % W
    ch = (row // W) % H
    c = (row // (W * H)) % N
    n = row // (W * H * N)
    base = ((n * N + c) * H + ch) * W
    x = tl.load(X + base + tl.arange(0, BLOCK))
    mean = tl.load(Mean + c)
    var = tl.load(Var + c)
    inv = tl.rsqrt(var + eps)
    y = (x - mean) * inv
    wgt = tl.load(Weight + c)
    b = tl.load(Bias + c)
    y = y * wgt + b
    # addcmul(y, y, y) = y + y*y
    out = y + y * y
    tl.store(Out + base + tl.arange(0, BLOCK), out)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        self.num_features = num_features
        self.register_buffer('weight', torch.ones(num_features))
        self.register_buffer('bias', torch.zeros(num_features))
        self._mean = None
        self._var = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        mean = torch.empty(C, device=x.device, dtype=torch.float32)
        var = torch.empty(C, device=x.device, dtype=torch.float32)
        _compute_stats_kernel[(C,)](x, mean, var, N, H, W, self.eps, BLOCK=1024)
        _norm_and_addcmul_kernel[(N * C * H,)](
            x, out, self.weight, self.bias, mean, var, self.eps, N, H, W, BLOCK=W
        )
        return out
