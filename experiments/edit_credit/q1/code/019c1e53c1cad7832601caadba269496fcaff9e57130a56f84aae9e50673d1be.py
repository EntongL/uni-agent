import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(x_ptr, out_ptr, condition, shift0, shift1,
                        batch_size, height, width,
                        BLOCK: tl.constexpr):
    total = batch_size * height * width
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for base in range(pid * BLOCK, total, num_progs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        b = offs // (height * width)
        rem = offs % (height * width)
        h = rem // width
        w = rem % width
        val = tl.load(x_ptr + offs, mask=mask, other=0.0)
        val = tl.where(val > condition, val, condition)
        # roll shifts (shift0, shift1) along dims (0, 1)
        src_b = (b - shift0) % batch_size
        src_h = (h - shift1) % height
        src_idx = (src_b * height + src_h) * width + w
        result = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
        result = tl.where(result > condition, result, condition)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size, height, width = x.shape
        BLOCK = 1024
        grid = (256,)
        _where_roll_kernel[grid](
            x, out,
            self.condition_tensor,
            self.shift[0], self.shift[1],
            batch_size, height, width,
            BLOCK=BLOCK,
        )
        return out
