import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(x_ptr, out_ptr, H, W, BLOCK: tl.constexpr):
    h = tl.program_id(0)
    nc = tl.program_id(1)
    w_offsets = tl.arange(0, BLOCK)
    w_mask = w_offsets < W
    # torch.roll(x, shifts=1, dim=2): out[h] = in[(h-1) % H]
    src_h = (h - 1 + H) % H
    # torch.roll(x, shifts=2, dim=3): out[w] = in[(w-2) % W]
    src_w = (w_offsets - 2 + W) % W
    base = nc * H * W
    vals = tl.load(x_ptr + base + src_h * W + src_w, mask=w_mask, other=0.0)
    result = tl.math.tanh(vals)
    tl.store(out_ptr + base + h * W + w_offsets, result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        grid = (H, N * C)
        _roll_tanh_kernel[(grid)](x, out, H, W, BLOCK=triton.next_power_of_2(W))
        return out
