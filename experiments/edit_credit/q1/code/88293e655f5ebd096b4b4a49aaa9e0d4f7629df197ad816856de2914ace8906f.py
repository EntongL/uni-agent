import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(x_ptr, out_ptr, condition, shift0, shift1,
                        batch_size, height, width, BLOCK: tl.constexpr):
    total = batch_size * height * width
    # Each program handles a contiguous tile of the output.
    # out[i,j,k] = clamped x[(i - shift0) mod B, (j - shift1) mod H, k]
    # where clamped(v) = max(v, condition)
    pid = tl.program_id(0)
    # linear index in output
    out_idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = out_idx < total
    # decode output coords
    k = out_idx % width
    tmp = out_idx // width
    j = tmp % height
    i = tmp // height
    # source coords (roll by shifts means out[i] = in[i - shift])
    src_i = (i - shift0) % batch_size
    src_j = (j - shift1) % height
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
        BLOCK = 1024
        total = batch_size * height * width
        grid = (256,)
        _where_roll_kernel[grid](
            x, out, condition, shift0, shift1,
            batch_size, height, width,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
