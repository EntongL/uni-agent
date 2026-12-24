import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(x_ptr, out_ptr, H, W, BLOCK: tl.constexpr):
    h = tl.program_id(0)
    w = tl.program_id(1)
    # roll shifts=(1,2) dims=(2,3): out[h,w] = x[(h-1)%H, (w-2)%W]
    src_h = (h - 1) % H
    src_w = (w - 2) % W
    # linear index over (batch*channels*H*W); batch*channels == 1 here but handle generally
    # x is 4D [N, C, H, W]; flatten N*C as outer
    n = tl.program_id(2)
    idx = (n * H + src_h) * W + src_w
    val = tl.load(x_ptr + idx)
    # tanh
    result = tl.math.tanh(val)
    out_idx = (n * H + h) * W + w
    tl.store(out_ptr + out_idx, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        grid = (H, W, N * C)
        _roll_tanh_kernel[grid](x, out, H, W, BLOCK=1)
        return out
