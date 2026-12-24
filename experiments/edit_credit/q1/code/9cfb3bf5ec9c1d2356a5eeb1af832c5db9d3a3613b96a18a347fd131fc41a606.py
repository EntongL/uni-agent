import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_kernel(x_ptr, out_ptr, w_ptr, C, HW, BHW,
                       BC: tl.constexpr, HC: tl.constexpr):
    # Reference: x = PReLU(x, w)  (w is the single PReLU weight)
    #            x = F.normalize(x, p=2, dim=1)   # per (b,c) channel over HW=H*W
    # One program handles one (b, c) channel. The channel is contiguous (H*W).
    # We reduce in chunks of HC=32 (one spatial row) with scalar accumulate/store
    # to keep the working block small and avoid a large per-program tile.
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C
    w = tl.load(w_ptr)

    base = b * BHW + c * HW

    # ---- Pass 1: PReLU + sum of squares over the whole channel ----
    s2 = tl.zeros((1,), dtype=tl.float32)
    for i in tl.static_range(BC):
        r0 = i * HC
        off = tl.arange(0, HC)
        xv = tl.load(x_ptr + base + r0 + off)
        p = tl.where(xv > 0.0, xv, xv * w)
        s2 += tl.sum(p * p, 0)
    inv = tl.rsqrt(s2 + 1e-12)

    # ---- Pass 2: PReLU again + normalize, write back ----
    for i in tl.static_range(BC):
        r0 = i * HC
        off = tl.arange(0, HC)
        xv = tl.load(x_ptr + base + r0 + off)
        p = tl.where(xv > 0.0, xv, xv * w)
        y = p * inv
        tl.store(out_ptr + base + r0 + off, y)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        BC = HW // W          # number of 32-wide (H*W / W) rows per channel
        HC = W                # width of each row (32)
        BHW = B * HW
        w = self.prelu.weight
        out = torch.empty_like(x)
        _prelu_norm_kernel[(B * C,)](x, out, w, C, HW, BHW, BC=BC, HC=HC)
        return out
