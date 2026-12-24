import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fwd_kernel(
    X, W, B, Y,
    N, C, HW, eps,
):
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C

    # per-channel spatial base: x[n, c, 0..HW-1]
    base = (n * C + c) * HW

    # ---- pass 1: sum of x (scalar per-element loop) ----
    s = 0.0
    for i in tl.range(0, HW):
        s += tl.load(X + base + i)
    mean = s / HW

    # ---- pass 2: sum of (x-mean)^2 ----
    q = 0.0
    for i in tl.range(0, HW):
        d = tl.load(X + base + i) - mean
        q += d * d
    var = q / HW
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + c)
    b = tl.load(B + c)

    # ---- pass 3: write ----
    ybase = (n * C + c) * HW
    for i in tl.range(0, HW):
        x = tl.load(X + base + i)
        tl.store(Y + ybase + i, (x - mean) * rstd * w + b)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        y = torch.empty_like(x)
        eps = self.eps
        _gn_fwd_kernel[(N * C,)](
            x, self.weight, self.bias, y,
            N, C, HW, eps,
        )
        return y
