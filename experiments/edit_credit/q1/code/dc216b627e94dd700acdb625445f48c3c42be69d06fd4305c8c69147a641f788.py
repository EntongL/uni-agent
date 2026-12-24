import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr,
                         S, H, W,
                         BLOCK_S: tl.constexpr, BLOCK_W: tl.constexpr):
    # one program (b, h) owns 65536 contiguous elems = S channels x W positions.
    # contiguous [B, S, H, W]; channel c row (b,h) base = (b*S + c)*H*W + h*W
    b = tl.program_id(0)
    h = tl.program_id(1)
    offs_s = tl.arange(0, BLOCK_S)
    offs_w = tl.arange(0, BLOCK_W)
    mask_s = offs_s < S
    mask_w = offs_w < W
    mask2 = mask_s[:, None] & mask_w[None, :]

    # pass 1: running scalar max over the full 65536-elem row (tiled by channel)
    m = float('-inf')
    for s0 in tl.range(0, S, BLOCK_S):
        s_idx = s0 + offs_s
        ptrs = x_ptr + b * S * H * W + s_idx[:, None] * (H * W) + h * W + offs_w[None, :]
        x = tl.load(ptrs, mask=mask2, other=float('-inf'))
        y = tl.math.tanh(x)
        m = tl.maximum(m, tl.max(y))

    # pass 2: normalize and store
    for s0 in tl.range(0, S, BLOCK_S):
        s_idx = s0 + offs_s
        ptrs = x_ptr + b * S * H * W + s_idx[:, None] * (H * W) + h * W + offs_w[None, :]
        x = tl.load(ptrs, mask=mask2, other=float('-inf'))
        y = tl.math.tanh(x)
        e = tl.exp(y - m)
        s = tl.sum(e)
        res = e / s
        optrs = out_ptr + b * S * H * W + s_idx[:, None] * (H * W) + h * W + offs_w[None, :]
        tl.store(optrs, res, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, S, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_S = min(triton.next_power_of_2(S), 8)
        BLOCK_W = triton.next_power_of_2(W)
        _tanh_softmax_kernel[(B, H)](
            x, out, S, H, W, BLOCK_S=BLOCK_S, BLOCK_W=BLOCK_W
        )
        return out
