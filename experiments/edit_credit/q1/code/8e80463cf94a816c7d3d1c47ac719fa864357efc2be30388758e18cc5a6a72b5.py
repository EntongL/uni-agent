import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_hw_kernel(X, Out,
                            C, HW,
                            BLOCK_C: tl.constexpr,
                            BLOCK_HW: tl.constexpr):
    """tanh then softmax over the flattened spatial axis (H*W) per (b, c)."""
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)

    base = X + (pid_b * C + pid_c) * HW
    out_base = Out + (pid_b * C + pid_c) * HW

    # ---- full softmax over HW (reduction of the full HW axis) ----
    hw_off = tl.arange(0, BLOCK_HW)
    m = float('-inf')
    l = 0.0
    for start in range(0, HW, BLOCK_HW):
        idx = start + hw_off
        mask = idx < HW
        x = tl.load(base + idx, mask=mask, other=float('-inf'))
        e = tl.exp(2.0 * x)
        y = (e - 1.0) / (e + 1.0)
        tl.store(out_base + idx, y, mask=mask)  # scratch = tanh(x)
        ym = tl.where(mask, y, float('-inf'))
        tmax = tl.max(ym)
        if tmax > m:
            l = l * tl.exp(m - tmax) + tl.sum(tl.exp(ym - tmax))
            m = tmax
        else:
            l = l + tl.sum(tl.exp(ym - m))
    rcp = 1.0 / l
    for start in range(0, HW, BLOCK_HW):
        idx = start + hw_off
        mask = idx < HW
        y = tl.load(out_base + idx, mask=mask, other=0.0)
        tl.store(out_base + idx, tl.exp(y - m) * rcp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        x2 = x.contiguous()
        out = torch.empty_like(x2)
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_HW = 256
        grid = (C, B)
        _tanh_softmax_hw_kernel[grid](x2, out, C, HW,
                                      BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
