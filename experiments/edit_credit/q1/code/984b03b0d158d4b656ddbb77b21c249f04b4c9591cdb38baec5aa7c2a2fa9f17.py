import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(x_ptr, out_ptr, h, w, H, W):
    # element index in output
    idx = tl.program_id(0)
    # output coords
    o_b = idx // (H * W)
    rem = idx % (H * W)
    o_h = rem // W
    o_w = rem % W
    # source coords: roll by shifts (1,2) along dims (2,3)
    # out[i] = x[i - shift]  => src = (o - shift) mod size
    s_h = (o_h - h) % H
    s_w = (o_w - w) % W
    src_idx = ((o_b * H + s_h) * W + s_w)
    val = tl.load(x_ptr + src_idx)
    # tanh
    result = tl.math.tanh(val)
    tl.store(out_ptr + idx, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # flatten leading dims into batch, last two are H, W
        H = shape[-2]
        W = shape[-1]
        leading = 1
        for s in shape[:-2]:
            leading *= s
        out = torch.empty_like(x)
        total = leading * H * W
        grid = (total,)
        _roll_tanh_kernel[grid](x, out, 1, 2, H, W)
        return out
