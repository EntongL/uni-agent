import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(x_ptr, out_ptr, W, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * W
    out_base = out_ptr + pid * W
    offs = tl.arange(0, BLOCK_W)
    mask = offs < W
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    row_max = tl.max(x, axis=0)
    e = tl.exp(x - row_max)
    denom = tl.sum(e, axis=0)
    s = e / denom
    y = tl.exp(s)
    tl.store(out_base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_W = triton.next_power_of_2(W)
        grid = (B * H,)
        _softmax_exp_kernel[grid](x, out, W, BLOCK_W=BLOCK_W)
        return out
