import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, B, HW, D, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    hws = pid * BLOCK_HW + tl.arange(0, BLOCK_HW)
    row_mask = hws < HW
    base = x_ptr + hws[:, None] * D
    for d in tl.static_range(D):
        offs = base + d
        x = tl.load(offs, mask=row_mask[:, None], other=0.0).to(tl.float32)
        t = tl.tanh(x)
        tl.store(out_ptr + (hws[:, None] * D + d), t, mask=row_mask[:, None])
    # reload the 3 tanh values and compute softmax
    base_out = out_ptr + hws[:, None] * D
    v0 = tl.load(base_out + 0, mask=row_mask, other=0.0)
    v1 = tl.load(base_out + 1, mask=row_mask, other=0.0)
    v2 = tl.load(base_out + 2, mask=row_mask, other=0.0)
    m = tl.maximum(tl.maximum(v0, v1), v2)
    e0 = tl.exp(v0 - m)
    e1 = tl.exp(v1 - m)
    e2 = tl.exp(v2 - m)
    s = e0 + e1 + e2
    r0 = e0 / s
    r1 = e1 / s
    r2 = e2 / s
    tl.store(base_out + 0, r0, mask=row_mask)
    tl.store(base_out + 1, r1, mask=row_mask)
    tl.store(base_out + 2, r2, mask=row_mask)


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
        _tanh_softmax_kernel[grid](x2, out, B, HW, D, BLOCK_HW=BLOCK_HW)
        return out.reshape(B, D, H, W)
