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


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        R = int(self.repeat_interleave_values)
        dim = int(self.repeat_interleave_dim)

        rep = x.repeat_interleave(R, dim)
        y = torch.empty(rep.shape, dtype=rep.dtype, device=rep.device)
        n = int(rep.numel())
        repf = rep.reshape(-1)
        yf = y.reshape(-1)

        BLOCK_SIZE = 256
        _tan_kernel[(triton.cdiv(n, BLOCK_SIZE),)](repf, yf, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
