import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(x_ptr, out_ptr, condition, shift0, shift1,
                        batch_size, height, width, BLOCK: tl.constexpr):
    # x shape: (batch_size, height, width), contiguous
    # out[i][j] = where(x[(i - shift0) mod B][(j - shift1) mod W] > cond,
    #                   x[...], cond)
    # total elements
    total = batch_size * height * width
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)
    # loop tiles across the flattened output
    # each program handles a contiguous chunk of the flattened output
    # We process BLOCK elements at a time.
    # Flatten index n -> i = n // (height*width), j = n % (height*width)
    # src_i = (i - shift0) mod batch_size
    # src_j = (j - shift1) mod width
    hw = height * width
    stride = num_progs * BLOCK
    for base in range(pid0 * BLOCK, total, stride):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        n = offs
        i = n // hw
        j = n % hw
        src_i = (i - shift0) % batch_size
        src_j = (j - shift1) % width
        src_idx = src_i * hw + src_j
        val = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
        result = tl.where(val > condition, val, condition)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        batch_size, height, width = x.shape
        out = torch.empty_like(x)
        shift0, shift1 = self.shift
        BLOCK = 1024
        grid = (256,)
        _where_roll_kernel[grid](
            x, out, self.condition_tensor, shift0, shift1,
            batch_size, height, width,
            BLOCK=BLOCK,
        )
        return out
