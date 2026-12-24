import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(Xp, Yp,
                         C, HW, NCHW,
                         BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    row = tl.program_id(0)
    ch = row % C
    n = row // C
    base = n * NCHW + ch * HW

    offs_c = tl.arange(0, BLOCK_C)
    offs_hw = tl.arange(0, BLOCK_HW)
    mask_c = offs_c < C
    offs = base + offs_c[:, None] * HW + offs_hw[None, :]
    mask = mask_c[:, None]

    x = tl.load(Xp + offs, mask=mask, other=float("-inf"))
    y = tl.sigmoid(2.0 * x) * 2.0 - 1.0          # tanh(x)

    m = tl.max(y, 1)                              # (BLOCK_C,)
    e = tl.exp(y - m[:, None])                    # numerically stable
    s = tl.sum(e, 1)
    out = e / s[:, None]
    out = tl.where(mask, out, 0.0)
    tl.store(Yp + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        NCHW = C * HW
        out = torch.empty_like(x)
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_HW = triton.next_power_of_2(HW)
        grid = (N * C,)  # one program per (n, ch) row of HW elements
        _tanh_softmax_kernel[grid](x, out, C, HW, NCHW,
                                   BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
