import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(x_ptr, out_ptr, H, W, BLOCK: tl.constexpr):
    # x is (B, C, H, W); roll shifts=(1,2) dims=(2,3)
    # out[b,c,h,w] = tanh(x[b,c,(h-1)%H,(w-2)%W])
    pid = tl.program_id(0)
    bc = tl.program_id(1)
    total = tl.cdiv(H, BLOCK) * W
    idx = pid
    if idx < total:
        h_block = idx // W
        w = idx % W
        h = h_block * BLOCK + tl.arange(0, BLOCK)
        h_mask = h < H
        src_h = (h - 1) % H
        src_w = (w - 2) % W
        base = bc * H * W
        vals = tl.load(x_ptr + base + (src_h * W) + src_w, mask=h_mask, other=0.0)
        result = tl.math.tanh(vals)
        tl.store(out_ptr + base + (h * W) + w, result, mask=h_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        BLOCK = 4
        grid = (triton.cdiv(H, BLOCK) * W, B * C)
        _roll_tanh_kernel[grid](x, out, H, W, BLOCK=BLOCK)
        return out
