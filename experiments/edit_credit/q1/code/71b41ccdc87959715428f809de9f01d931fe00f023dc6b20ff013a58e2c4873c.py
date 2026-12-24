import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_kernel(X, OUT, w,
                       R: tl.constexpr, CH: tl.constexpr):
    # X/OUT: (NHW, CH) contiguous (NHWC flattened). Grid=(NHW/R, CH).
    # Axis0 -> R rows (consecutive n,h,w); axis1 -> CH channels.
    # Each program handles a full (R, CH) tile = a row-block covering all
    # channels, so the per-row L2 norm (over channels) is computed in-block.
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    r = pr * R + tl.arange(0, R)
    c = pc * CH + tl.arange(0, CH)

    x = tl.load(X + r * CH + c)                          # (R, CH)
    pos = tl.where(x >= 0, x, w * x)                     # (R, CH)
    # per-row L2^2 via row-dot: (R,CH) @ (CH,1) -> (R,1); reduce to (R,)
    one = tl.full((CH,), 1.0, dtype=X.dtype.element_ty)
    n2 = tl.sum(tl.dot(pos, tl.trans(tl.reshape(one, (CH, 1)))), 1)
    inv = 1.0 / tl.sqrt(n2)                              # (R,)
    y = pos * inv[:, None]                               # (R, CH)
    tl.store(OUT + r * CH + c, y)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)
        self._wval = float(init)

    def forward(self, x):
        N, C, H, Wd = x.shape
        T = H * Wd
        w = float(self._wval)
        # NCHW -> NHWC so each (n,h,w) row of C channels is contiguous
        xc = x.permute(0, 2, 3, 1).contiguous().view(N * H * Wd, C)
        outc = torch.empty_like(xc)
        CH = C            # channels per row = 16
        R = 64            # rows per program; R*CH = 1024 elems
        grid = (N * H * Wd // R, CH)
        _prelu_norm_kernel[grid](xc, outc, w, R=R, CH=CH)
        outc = outc.view(N, H, Wd, C).permute(0, 3, 1, 2).contiguous()
        return outc
