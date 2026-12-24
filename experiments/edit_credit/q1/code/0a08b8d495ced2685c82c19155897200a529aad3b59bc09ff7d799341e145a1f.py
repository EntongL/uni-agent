import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tan_kernel(SRC, DST, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    v = tl.load(SRC + offs, mask=mask)
    y = tl.sin(v) / tl.cos(v)
    tl.store(DST + offs, y, mask=mask)


@triton.jit
def _tan_loop_kernel(SRC, DST, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK_SIZE, n, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n
        v = tl.load(SRC + offs, mask=mask)
        y = tl.sin(v) / tl.cos(v)
        tl.store(DST + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        r = int(self.repeat_interleave_values)
        dim = int(self.repeat_interleave_dim)

        # Build the repeated source with torch (indexing handled by framework);
        # the tan reduction itself stays in a real Triton kernel.
        src = torch.repeat_interleave(x, r, dim)
        y = torch.empty_like(src)
        n = int(src.numel())
        sf = src.reshape(-1)
        yf = y.reshape(-1)

        BLOCK_SIZE = 1024
        if n <= 65536:
            _tan_kernel[(triton.cdiv(n, BLOCK_SIZE),)](sf, yf, n, BLOCK_SIZE=BLOCK_SIZE)
        else:
            _tan_loop_kernel[(256,)](sf, yf, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
