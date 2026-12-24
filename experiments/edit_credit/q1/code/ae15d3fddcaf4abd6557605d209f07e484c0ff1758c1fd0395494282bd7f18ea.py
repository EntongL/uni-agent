import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(x_ptr, out_ptr, h, w, shift_h, shift_w, BLOCK: tl.constexpr):
    # x is (N, C, H, W) contiguous; roll along dims (2,3) by (shift_h, shift_w)
    n = tl.num_programs(0)
    total = tl.cdiv(h * w, BLOCK)
    for p in range(tl.program_id(0), total, n):
        idx = p * BLOCK + tl.arange(0, BLOCK)
        mask = idx < h * w
        # output position (i, j) gets input from ((i - shift_h) mod h, (j - shift_w) mod w)
        i = idx // w
        j = idx % w
        src_i = (i - shift_h) % h
        src_j = (j - shift_w) % w
        src_idx = src_i * w + src_j
        val = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
        result = tl.math.tanh(val)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # flatten leading dims into (N, C, H, W) handling
        # reference assumes 4D; generalise: roll on last two dims
        h = shape[-2]
        w = shape[-1]
        leading = 1
        for s in shape[:-2]:
            leading *= s
        out = torch.empty_like(x)
        BLOCK = 64
        grid = (1,)
        _roll_tanh_kernel[grid](x, out, h, w, 1, 2, BLOCK=BLOCK)
        return out
