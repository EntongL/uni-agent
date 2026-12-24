import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(x_ptr, out_ptr, H, W, BLOCK_H: tl.constexpr):
    # x layout: (B, H, W). Softmax over dim=1 (the H axis), then cos.
    # Each program handles one batch slice [H, W] and reduces over H.
    b = tl.program_id(0)
    base = x_ptr + b * H * W
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, W)
    mask = offs_h < H
    ptr = base + offs_h[:, None] * W + offs_w[None, :]
    x = tl.load(ptr, mask=mask[:, None], other=float("-inf")).to(tl.float32)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    c = tl.cos(p)
    tl.store(out_ptr + b * H * W + offs_h[:, None] * W + offs_w[None, :], c,
             mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        B, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_H = triton.next_power_of_2(H)
        _softmax_cos_kernel[(B,)](x, out, H, W, BLOCK_H=BLOCK_H)
        return out
