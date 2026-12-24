import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, HW, D, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    hws = pid * BLOCK_HW + tl.arange(0, BLOCK_HW)
    row_mask = hws < HW
    x0 = tl.load(x_ptr + hws * D + 0, mask=row_mask, other=0.0).to(tl.float32)
    x1 = tl.load(x_ptr + hws * D + 1, mask=row_mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + hws * D + 2, mask=row_mask, other=0.0).to(tl.float32)
    # tanh(x) = 2/(1+exp(-2x)) - 1
    t0 = 2.0 / (1.0 + tl.exp(-2.0 * x0)) - 1.0
    t1 = 2.0 / (1.0 + tl.exp(-2.0 * x1)) - 1.0
    t2 = 2.0 / (1.0 + tl.exp(-2.0 * x2)) - 1.0
    # softmax over the 3 channels
    m = tl.maximum(tl.maximum(t0, t1), t2)
    e0 = tl.exp(t0 - m)
    e1 = tl.exp(t1 - m)
    e2 = tl.exp(t2 - m)
    s = e0 + e1 + e2
    r0 = e0 / s
    r1 = e1 / s
    r2 = e2 / s
    obase = out_ptr + hws * D
    tl.store(obase + 0, r0, mask=row_mask)
    tl.store(obase + 1, r1, mask=row_mask)
    tl.store(obase + 2, r2, mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, D, H, W = x.shape
        HW = H * W
        x2 = x.reshape(B * HW, D)
        out = torch.empty_like(x2)
        BLOCK_HW = 128
        grid = (triton.cdiv(B * HW, BLOCK_HW),)
        _tanh_softmax_kernel[grid](x2, out, HW, D, BLOCK_HW=BLOCK_HW)
        return out.reshape(B, D, H, W)
