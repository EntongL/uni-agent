import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_sigmoid_kernel(
    x_ptr, out_ptr,
    H, W, OH, OW, C,
):
    # One program per (n, c) plane. The inner tile sum over input columns is
    # vectorized; the input-row loop is over the static bound OH (the square
    # adaptive-pool output size, a constexpr at compile time).
    n = tl.program_id(0)
    c = tl.program_id(1)

    plane = x_ptr + (n * C + c) * H * W
    obase = out_ptr + (n * C + c) * OH * OW

    for f in tl.static_range(OH):
        # adaptive avg pool input row/col index ranges for output cell (f, e)
        ih0 = (f * H) // OH
        ih1 = ((f + 1) * H) // OH
        for e in tl.static_range(OW):
            iw0 = (e * W) // OW
            iw1 = ((e + 1) * W) // OW

            s = 0.0
            for r in range(ih0, ih1):
                cols = iw0 + tl.arange(0, OW)
                m = cols < iw1
                v = tl.load(plane + r * W + cols, mask=m, other=0.0)
                s += tl.sum(v)
            s = s / (iw1 - iw0)
            s = tl.sigmoid(s)
            tl.store(obase + f * OW + e, s)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.out_features = out_features

    def forward(self, x):
        N, C, H, W = x.shape
        OH = OW = self.out_features
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)
        _adaptive_avgpool2d_sigmoid_kernel[(N, C)](
            x, out, H, W, OH, OW, C,
        )
        return out
