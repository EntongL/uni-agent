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
        b = pos // W
        w = pos % W
        base_off = b * (C * W) + w
        in_ptrs = x_ptr + base_off[:, None] + offs_c[None, :] * W
        out_ptrs = out_ptr + base_off[:, None] + offs_c[None, :] * W
        m2d = pos_mask[:, None] & c_mask[None, :]
        x = tl.load(in_ptrs, mask=m2d, other=float('-inf'))
        x_max = tl.max(x, axis=1)
        exp = tl.exp(x - x_max[:, None])
        sum_exp = tl.sum(exp, axis=1)
        logsumexp = x_max + tl.log(sum_exp)
        log_softmax = x - logsumexp[:, None]
        out = tl.abs(log_softmax)
        tl.store(out_ptrs, out, mask=m2d)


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
