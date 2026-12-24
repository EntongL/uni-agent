import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // (H * W)
    rem = row % (H * W)
    h = rem // W
    w = rem % W

    base = b * C * H * W + h * W + w
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C

    # gather x[c, h, w] over contiguous dim1 (c)
    vals = tl.load(x_ptr + base + offs * (H * W), mask=mask)
    vals = tl.tanh(vals)

    m = tl.max(vals, 0)
    e = tl.exp(vals - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    out = e / s

    tl.store(out_ptr + base + offs * (H * W), out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_C = triton.next_power_of_2(C)
        grid = (B * H * W,)
        _tanh_softmax_kernel[grid](x, out, B, C, H, W, BLOCK_C=BLOCK_C)
        return out
