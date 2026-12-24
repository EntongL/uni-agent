import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, HW, D, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    hws = pid * BLOCK_HW + tl.arange(0, BLOCK_HW)
    row_mask = hws < HW
    base = x_ptr + hws[:, None] * D
    for d in tl.static_range(D):
        offs = base + d
        x = tl.load(offs, mask=row_mask[:, None], other=0.0).to(tl.float32)
        # tanh(x) = 2 * sigmoid(2x) - 1 = 2/(1+exp(-2x)) - 1
        t = 2.0 / (1.0 + tl.exp(-2.0 * x)) - 1.0
        tl.store(out_ptr + (hws[:, None] * D + d), t, mask=row_mask[:, None])
    # reload the D tanh values and compute softmax over D
    base_out = out_ptr + hws[:, None] * D
    m = tl.full([BLOCK_HW], float("-inf"), tl.float32)
    s = tl.zeros([BLOCK_HW], tl.float32)
    for d in tl.static_range(D):
        v = tl.load(base_out + d, mask=row_mask, other=float("-inf"))
        m = tl.maximum(m, v)
    for d in tl.static_range(D):
        v = tl.load(base_out + d, mask=row_mask, other=float("-inf"))
        s += tl.exp(v - m)
    for d in tl.static_range(D):
        v = tl.load(base_out + d, mask=row_mask, other=float("-inf"))
        r = tl.exp(v - m) / s
        tl.store(base_out + d, r, mask=row_mask)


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
