import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_sigmoid_kernel(
    x_ptr, out_ptr,
    C,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
):
    # One program per (n, c) plane. OH is the square adaptive-pool output size
    # (constexpr), so the output-cell loops are statically unrolled. The input
    # row range for each output cell, ih0/ih1, is data-dependent, so it is a
    # plain (dynamic) range -- a legal Triton loop -- and the per-window sum is
    # a masked, vectorized column load. The adaptive index math
    # floor((k * H) // OH) matches torch.nn.AdaptiveAvgPool2d exactly.
    n = tl.program_id(0)
    c = tl.program_id(1)

    plane = x_ptr + (n * C + c) * H * W
    obase = out_ptr + (n * C + c) * OH * OH

    for f in tl.static_range(OH):
        ih0 = (f * H) // OH
        ih1 = ((f + 1) * H) // OH
        for e in tl.static_range(OH):
            iw0 = (e * W) // OH
            iw1 = ((e + 1) * W) // OH

            s = 0.0
            for r in range(ih0, ih1):
                cols = iw0 + tl.arange(0, OH)
                m = cols < iw1
                v = tl.load(plane + r * W + cols, mask=m, other=0.0)
                s += tl.sum(v)
            s = s / (iw1 - iw0)
            s = tl.sigmoid(s)
            tl.store(obase + f * OH + e, s)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.out_features = out_features

    def forward(self, x):
        N, C, H, W = x.shape
        OH = self.out_features
        out = torch.empty((N, C, OH, OH), dtype=x.dtype, device=x.device)
        _adaptive_avgpool2d_sigmoid_kernel[(N, C)](
            x, out, C, H, W, OH,
        )
        return out
