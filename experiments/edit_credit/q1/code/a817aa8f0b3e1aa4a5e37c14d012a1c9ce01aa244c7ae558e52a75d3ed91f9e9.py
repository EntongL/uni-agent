import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_rem_kernel(
    X, W, B, Y,
    C, H, Wd, S, eps,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = n * C * S + c * S
    idx = tl.arange(0, BLOCK)
    m = idx < S
    x = tl.load(X + base + idx, mask=m, other=0.0).to(tl.float32)
    cnt = tl.sum(m.to(tl.float32), axis=0)
    mean = tl.sum(x, axis=0) / cnt
    d = x - mean
    var = tl.sum(d * d, axis=0) / cnt
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + c).to(tl.float32)
    b = tl.load(B + c).to(tl.float32)
    y = d * rstd * w + b
    # remainder(y, 2.0) for positive divisor 2.0 == fmod == y - floor(y/2.0)*2.0
    y = y - tl.floor(y * 0.5) * 2.0
    tl.store(Y + base + idx, y.to(Y.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)

    def forward(self, x):
        y = torch.empty_like(x)
        B, C, H, Wd = x.shape
        S = H * Wd
        eps = self.group_norm.eps
        w = self.group_norm.weight
        b = self.group_norm.bias
        BLOCK = triton.next_power_of_2(S)
        _gn_rem_kernel[(B, C)](
            x, w, b, y,
            C, H, Wd, S, eps,
            BLOCK=BLOCK,
        )
        return y
