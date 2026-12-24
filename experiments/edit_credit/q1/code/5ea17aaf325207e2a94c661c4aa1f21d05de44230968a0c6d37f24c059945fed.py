import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(x_ptr, out_ptr, M, N, clip_value, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col_off = tl.arange(0, BLOCK)
    mask = col_off < N
    x = tl.load(x_ptr + row * N + col_off, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, -clip_value), clip_value)
    for k in tl.range(0, 3):
        tl.store(out_ptr + k * M * N + row * N + col_off, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((3, M, N), dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (M,)
        _clip_stack_kernel[(grid,)](x, out, M, N, self.clip_value, BLOCK=BLOCK)
        if self.stack_dimension == 0:
            return out
        else:
            return torch.transpose(out, 0, 1)
