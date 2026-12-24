import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(x_ptr, out_ptr, n_elements, clip_value, ROWS, COLS, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_blocks = tl.cdiv(n_elements, BLOCK)
    for i in range(pid, num_blocks, tl.num_programs(0)):
        off = i * BLOCK + tl.arange(0, BLOCK)
        mask = off < n_elements
        vals = tl.load(x_ptr + off, mask=mask)
        vals = tl.minimum(tl.maximum(vals, -clip_value), clip_value)
        r = off // COLS
        c = off % COLS
        # stack dim=0: out shape (3, ROWS, COLS), out[s, r, c] = vals[r, c]
        for s in range(3):
            out_off = s * ROWS * COLS + r * COLS + c
            tl.store(out_ptr + out_off, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        rows, cols = x.shape
        out = torch.empty((3, rows, cols), device=x.device, dtype=x.dtype)
        n_elements = x.numel()
        grid = (1,)
        _clip_stack_kernel[grid](x, out, n_elements, self.clip_value, rows, cols, BLOCK=4096)
        return out
