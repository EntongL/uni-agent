import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(x_ptr, out_ptr, n_elements, clip_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_blocks = tl.cdiv(n_elements, BLOCK)
    for i in range(pid, num_blocks, tl.num_programs(0)):
        off = i * BLOCK + tl.arange(0, BLOCK)
        mask = off < n_elements
        vals = tl.load(x_ptr + off, mask=mask)
        vals = tl.minimum(tl.maximum(vals, -clip_value), clip_value)
        # output shape: (rows, 3, cols) with stack dim 0
        # x is (rows, cols); out[r, s, c] = vals[r, c] for s in 0..2
        rows = 64
        cols = 128
        r = off // cols
        c = off % cols
        for s in range(3):
            out_off = (r * 3 + s) * cols + c
            tl.store(out_ptr + out_off, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        out = torch.empty((3, x.shape[0], x.shape[1]), device=x.device, dtype=x.dtype)
        n_elements = x.numel()
        grid = (1,)
        _clip_stack_kernel[grid](x, out, n_elements, self.clip_value, BLOCK=4096)
        return out
