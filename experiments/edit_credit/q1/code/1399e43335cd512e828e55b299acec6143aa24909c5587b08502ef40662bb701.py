import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_tanh_kernel(x_ptr, out_ptr, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * width
    best_val = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
    best_idx = tl.full([BLOCK], 0, dtype=tl.int32)
    for start in range(0, width, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < width
        vals = tl.load(base + offs, mask=mask, other=float('-inf'))
        # global max so far including this block
        cur_max = tl.maximum(best_val, vals)
        # where vals is the new max, update index
        new_idx = tl.where(vals > best_val, offs, best_idx)
        best_val = cur_max
        best_idx = new_idx
    # overall max value and its first index
    max_val = tl.max(best_val)
    # first index achieving max_val
    result_idx = tl.min(tl.where(best_val == max_val, best_idx, width))
    result = tl.math.tanh(result_idx.to(tl.float32))
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        width = shape[-1]
        flat = x.reshape(-1, width)
        rows = flat.shape[0]
        out = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
        BLOCK = 256
        grid = (rows,)
        _argmax_tanh_kernel[grid](flat, out, width, BLOCK=BLOCK)
        result = out.reshape(shape[0], 1, 1, width)
        return result
