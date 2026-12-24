import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(x_ptr, out_ptr, B, C, H, W):
    idx = tl.program_id(0)
    # idx = ((b * C) + c) * H * W + h * W + w
    o_w = idx % W
    o_h = (idx // W) % H
    o_c = (idx // (W * H)) % C
    o_b = idx // (W * H * C)
    # torch.roll shifts=(1,2) along dims=(2,3): out[b,c,h,w] = x[b,c,(h-1)%H,(w-2)%W]
    s_h = (o_h - 1) % H
    s_w = (o_w - 2) % W
    src = ((o_b * C + o_c) * H + s_h) * W + s_w
    tl.store(out_ptr + idx, tl.math.tanh(tl.load(x_ptr + src)))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        H, W = x.shape[-2], x.shape[-1]
        C = x.shape[-3]
        B = x.shape[0]
        out = torch.empty_like(x)
        _roll_tanh_kernel[(B * C * H * W,)](x, out, B, C, H, W)
        return out
