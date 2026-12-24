import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(x_ptr, out_ptr, cond, batch_size, height, width,
                        shift0, shift1, BLOCK: tl.constexpr):
    total = batch_size * height * width
    num_progs = tl.num_programs(0)
    prog_id = tl.program_id(0)
    for base in range(prog_id * BLOCK, total, num_progs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        idx = tl.where(mask, offs, 0)
        # source position (b, h, w) - we iterate over source indices
        b = idx // (height * width)
        rem = idx % (height * width)
        h = rem // width
        w = rem % width
        # clamp source value
        x_val = tl.load(x_ptr + idx, mask=mask, other=0.0)
        result = tl.where(x_val > cond, x_val, cond)
        # destination: torch.roll moves element at i to (i + shift) % n
        # so out[(b+shift0)%B, (h+shift1)%H, w] = clamped_x[b,h,w]
        db = (b + shift0) % batch_size
        dh = (h + shift1) % height
        dw = w
        dst_idx = (db * height + dh) * width + dw
        tl.store(out_ptr + dst_idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        batch_size, height, width = x.shape
        out = torch.empty_like(x)
        BLOCK = 4096
        grid = (256,)
        _where_roll_kernel[grid](
            x, out,
            float(self.condition_tensor),
            batch_size, height, width,
            self.shift[0], self.shift[1],
            BLOCK=BLOCK,
        )
        return out
