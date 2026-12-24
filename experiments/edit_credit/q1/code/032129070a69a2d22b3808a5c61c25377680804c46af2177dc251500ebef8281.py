import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(
    x_ptr, out_ptr,
    C,  # reduction dim size (channels)
    W,  # inner (h*w) elements per batch
    NUM_POS,
    BLOCK_C: tl.constexpr,
    BLOCK_POS: tl.constexpr,
):
    # Grid is fixed at 256 programs; loop over position tiles.
    offs_c = tl.arange(0, BLOCK_C)
    c_mask = offs_c < C
    for pos_start in range(0, NUM_POS, BLOCK_POS):
        pos = pos_start + tl.arange(0, BLOCK_POS)
        pos_mask = pos < NUM_POS
        # x layout [batch, C, W]; element (b, c, w) at (b*C + c)*W + w.
        # For position p = b*W + w: base offset = b*C*W + w, channels stride W.
        # base = x_ptr + (b*C*W + w) = x_ptr + b*(C*W) + w
        # p = b*W + w  ->  b = p // W, w = p % W
        b = pos // W
        w = pos % W
        base_off = b * (C * W) + w
        ptrs = x_ptr + base_off[:, None] + offs_c[None, :] * W
        m2d = pos_mask[:, None] & c_mask[None, :]
        x = tl.load(ptrs, mask=m2d, other=float('-inf'))
        x_max = tl.max(x, axis=1)
        exp = tl.exp(x - x_max[:, None])
        sum_exp = tl.sum(exp, axis=1)
        logsumexp = x_max + tl.log(sum_exp)
        out = tl.abs(logsumexp[:, None] - x)
        tl.store(ptrs, out, mask=m2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.dim() == 4:
            batch, c, h, w = x.shape
            W = h * w
            num_pos = batch * W
        else:
            batch, c = x.shape
            W = 1
            num_pos = batch
        BLOCK_C = triton.next_power_of_2(c)
        BLOCK_POS = 128
        _logsoftmax_abs_kernel[(256,)](
            x, out, c, W, num_pos,
            BLOCK_C=BLOCK_C, BLOCK_POS=BLOCK_POS,
            num_warps=4,
        )
        return out
