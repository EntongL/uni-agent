import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(x_ptr, out_ptr, condition, shift0, shift1,
                        batch_size, height, width, BLOCK: tl.constexpr):
    total = batch_size * height * width
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for base in range(pid * BLOCK, total, num_progs * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        b = idx // (height * width)
        rem = idx % (height * width)
        h = rem // width
        w = rem % width
        # torch.roll shifts by (shift0, shift1) along dims (0, 1):
        # out[b, h, w] = x[(b - shift0) % B, (h - shift1) % H, w]
        # add modulus before % to keep operand non-negative (Triton % truncates)
        src_b = (b - shift0 + batch_size) % batch_size
        src_h = (h - shift1 + height) % height
        src_idx = src_b * height * width + src_h * width + w
        src_val = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
        src_val = tl.where(src_val > condition, src_val, condition)
        tl.store(out_ptr + idx, src_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size, height, width = x.shape
        condition = float(self.condition_tensor)
        BLOCK = 1024
        grid = (256,)
        _where_roll_kernel[grid](
            x, out,
            condition,
            self.shift[0], self.shift[1],
            batch_size, height, width,
            BLOCK=BLOCK,
        )
        return out
