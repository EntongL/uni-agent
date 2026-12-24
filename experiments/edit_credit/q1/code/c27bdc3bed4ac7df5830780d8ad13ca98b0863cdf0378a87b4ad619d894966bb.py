import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_sigmoid_kernel(
    x_ptr, out_ptr,
    H, W, OH, OW, C,
):
    # One program per output element. Flat 1D grid over N*C*OH*OW.
    pid = tl.program_id(0)

    e = pid % OW
    d = pid // OW
    f = d % OH
    g = d // OH
    c = g % C
    n = g // C

    # adaptive avg pool input index ranges for output cell (f, e)
    ih0 = (f * H) // OH
    ih1 = ((f + 1) * H) // OH
    iw0 = (e * W) // OW
    iw1 = ((e + 1) * W) // OW

    base = x_ptr + n * H * W + c * H
    s = 0.0
    cnt = 0.0
    for r in range(ih0, ih1):
        for cc in range(iw0, iw1):
            s += tl.load(base + r * W + cc)
            cnt += 1.0

    s = s / cnt
    s = tl.sigmoid(s)
    tl.store(out_ptr + pid, s)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.out_features = out_features

    def forward(self, x):
        N, C, H, W = x.shape
        OH = OW = self.out_features
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)
        total = N * C * OH * OW
        _adaptive_avgpool2d_sigmoid_kernel[(total,)](
            x, out, H, W, OH, OW, C,
        )
        return out
