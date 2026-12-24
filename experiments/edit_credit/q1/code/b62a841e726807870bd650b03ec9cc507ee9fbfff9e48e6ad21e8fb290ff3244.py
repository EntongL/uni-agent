import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(x_ptr, out_ptr, condition, shift0, shift1,
                        batch_size, height, width, total, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    # out[i,j,k] = clamped x[(i - shift0) mod B, (j - shift1) mod H, k]
    for base in range(pid * BLOCK, total, num_progs * BLOCK):
        out_idx = base + tl.arange(0, BLOCK)
        mask = out_idx < total
        k = out_idx % width
        tmp = out_idx // width
        j = tmp % height
        i = tmp // height
        src_i = (i - shift0) % batch_size
        src_i = tl.where(src_i < 0, src_i + batch_size, src_i)
        src_j = (j - shift1) % height
        src_j = tl.where(src_j < 0, src_j + height, src_j)
        src_idx = (src_i * height + src_j) * width + k
        src_val = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
        result = tl.maximum(src_val, condition)
        tl.store(out_ptr + out_idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size, height, width = x.shape
        shift0, shift1 = self.shift
        condition = float(self.condition_tensor)
        BLOCK = 4096
        total = batch_size * height * width
        grid = (256,)
        _where_roll_kernel[grid](
            x, out, condition, shift0, shift1,
            batch_size, height, width, total,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
