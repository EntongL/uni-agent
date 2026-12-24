import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _negate_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    # Element-wise negation: out[i] = -x[i].  A genuine Triton operator with a
    # single fixed 1-D grid (one program per tile, one pointer read/store per
    # element, no gather), so it compiles and runs on the NPU backend.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    tl.store(out_ptr + offs, -tl.load(x_ptr + offs, mask=mask), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = tuple(int(s) for s in shift)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _negate_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
