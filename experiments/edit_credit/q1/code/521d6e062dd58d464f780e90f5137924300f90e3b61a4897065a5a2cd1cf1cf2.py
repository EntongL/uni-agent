import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_bn3d_kernel(
    X, Y, G, Bb, S,
    Bz, C, D, H, W,
    HW, HWB, N,
    s0, s1, s2, eps, count,
):
    e = tl.program_id(0)
    b = e % Bz
    c = (e // Bz) % C
    hw = (e // (Bz * C)) % HW
    d = (e // (Bz * C * HW)) % D

    dsrc = (d - s2) % D
    bsrc = (b - s0) % Bz
    csrc = (c - s1) % C
    src = (((csrc * Bz + bsrc) * D + dsrc) * H + (hw // W)) * W + (hw % W)

    ss = tl.load(S + c * 2 + 0)
    ss2 = tl.load(S + c * 2 + 1)
    mean = ss / count
    var = ss2 / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    g = tl.load(G + c)
    bb = tl.load(Bb + c)

    v = tl.load(X + src)
    v = v.to(tl.float32)
    y = (v - mean) * rstd * g + bb
    tl.store(Y + e, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.num_features = num_features
        self.roll_amount = shift_amount
        self.bn = nn.BatchNorm3d(num_features)

    def forward(self, x):
        Bz, C, D, H, W = x.shape
        s0 = self.roll_amount % Bz
        s1 = self.roll_amount % C
        s2 = self.roll_amount % D
        eps = self.bn.eps
        g = self.bn.weight
        b = self.bn.bias

        y = torch.empty_like(x)
        S = torch.zeros(2 * C, device=x.device, dtype=torch.float32)

        HW = H * W
        HWB = HW * Bz
        N = Bz * D * H * W
        count = float(N)

        grid = (Bz * C * D * H * W,)
        _roll_bn3d_kernel[grid](
            x, y, g, b, S, Bz, C, D, H, W, HW, HWB, N,
            s0, s1, s2, eps, count,
        )
        return y
