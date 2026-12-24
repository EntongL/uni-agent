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
        # output position (b, h, w)
        b = idx // (height * width)
        rem = idx % (height * width)
        h = rem // width
        w = rem % width
        # source position: roll by (shift0, shift1) means
        # out[b,h,w] = x[(b - shift0) % B, (h - shift1) % H, w]
        sb = (b - shift0) % batch_size
        sh = (h - shift1) % height
        sw = w
        src_idx = (sb * height + sh) * width + sw
        x_val = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
        result = tl.where(x_val > cond, x_val, cond)
        tl.store(out_ptr + idx, result, mask=mask)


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
            self.condition_tensor,
            batch_size, height, width,
            self.shift[0], self.shift[1],
            BLOCK=BLOCK,
        )
        return out
