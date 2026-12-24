import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(x_ptr, out_ptr, H, W, BLOCK: tl.constexpr):
    # x shape: (N, C, H, W), roll shifts (1,2) along dims (2,3)
    # out[n, c, h, w] = tanh(x[n, c, (h-1)%H, (w-2)%W])
    idx = tl.program_id(0)
    # total elements along H*W for a given (n,c)
    # We process one (n, c) plane per program, iterating over H*W
    nc = idx
    # compute n and c
    # We'll just handle the full 4D by flattening; but simpler:
    # each program handles one output element index in the H*W grid for a given (n,c)
    # Actually let's do: grid over all elements
    # For simplicity with small tensor, one program per output element
    h = (idx % W)  # this won't work for 4D; let's redo
    # Better: grid = total number of elements, each program does one element
    # linear index -> (n, c, h, w)
    # But we don't know N, C. Let's pass them.
    pass


@triton.jit
def _roll_tanh_kernel2(x_ptr, out_ptr, N, C, H, W, BLOCK: tl.constexpr):
    # grid over N*C*H*W / BLOCK
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N * C * H * W
    mask = offs < total
    # linear index -> (n, c, h, w)
    w = offs % W
    hw = offs // W
    h = hw % H
    nc = hw // H
    # source: roll by (1,2) along (2,3)
    # out[n,c,h,w] = x[n,c,(h-1+H)%H, (w-2+W)%W]
    src_h = (h - 1 + H) % H
    src_w = (w - 2 + W) % W
    src_idx = ((nc * H + src_h) * W + src_w)
    val = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
    result = tl.math.tanh(val)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        total = N * C * H * W
        BLOCK = 128
        grid = (triton.cdiv(total, BLOCK),)
        _roll_tanh_kernel2[grid](x, out, N, C, H, W, BLOCK=BLOCK)
        return out
