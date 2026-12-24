import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_erf_kernel(x_ptr, w_ptr, out_ptr,
                      N, HW, C,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # NCHW flattened: idx = ((b*C + c)*HW + hw). channel = (idx // HW) % C
    c = (offs // HW) % C
    x = tl.load(x_ptr + offs, mask=mask)
    w = tl.load(w_ptr + c, mask=mask)
    y = tl.where(x > 0, x, w * x)
    # erf(y) via Abramowitz & Stegun 7.1.26, fully inlined (no helper call)
    sign = tl.where(y < 0, -1.0, 1.0)
    ax = tl.abs(y)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    p1 = 1.061405429 * t - 1.453152027
    p2 = p1 * t + 1.421413741
    p3 = p2 * t - 0.284496337
    p4 = p3 * t + 0.254829592
    poly = p4 * t
    e = tl.exp(-ax * ax)
    val = 1.0 - poly * e
    res = sign * val
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.num_channels = num_channels
        self.prelu = nn.PReLU(num_channels)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        N = B * C * HW
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _prelu_erf_kernel[grid](x, self.prelu.weight, out, N, HW, C, BLOCK_SIZE=BLOCK_SIZE)
        return out
