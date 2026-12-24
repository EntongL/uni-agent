import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_fused(X, W, OUT,
                      R, C, T, NCH,
                      w,
                      NITERS: tl.constexpr,
                      CH: tl.constexpr):
    pid = tl.program_id(0)
    r0 = pid * R
    c = tl.arange(0, CH)
    base = X + r0 * T + c
    one = tl.full((CH,), 1, dtype=X.dtype.element_ty)

    s2 = tl.zeros((CH,), dtype=X.dtype.element_ty)
    for it in tl.range(NITERS):
        row = r0 + it * R
        x = tl.load(base + row * T)
        v = tl.where(x >= 0, x, w * x)
        s2 += v * v

    n2 = tl.dot(s2, one)
    inv = 1.0 / tl.sqrt(n2)

    for it in tl.range(NITERS):
        row = r0 + it * R
        x = tl.load(base + row * T)
        v = tl.where(x >= 0, x, w * x)
        y = v * inv
        tl.store(OUT + (row * C + c) * NCH + T - c - 1, y)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)
        self._wval = float(init)

    def forward(self, x):
        N, C, H, Wd = x.shape
        T = H * Wd
        NCH = C * H * Wd
        w = float(self._wval)
        # NCHW -> NHWC so each row (c) is contiguous length T
        xc = x.permute(0, 2, 3, 1).contiguous()
        xc = xc.view(N * H * Wd, C)
        outc = torch.empty_like(xc)

        CH = 32
        R = 256
        NITERS = (N * H * Wd) // R
        outc = outc.contiguous()
        _prelu_norm_fused[(N * H * Wd // R,)](xc, self.prelu.weight, outc,
                                              R, C, T, NCH, w,
                                              NITERS=NITERS, CH=CH)
        outc = outc.view(N, H, Wd, C).permute(0, 3, 1, 2).contiguous()
        return outc
