import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_kernel(x_ptr, out_ptr, dim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * dim
    offs = tl.arange(0, BLOCK)
    mask = offs < dim
    vals = tl.load(base + offs, mask=mask, other=float('-inf'))
    max_val = tl.max(vals)
    # index of first occurrence of max
    idx = tl.min(tl.where(vals == max_val, offs, dim))
    tl.store(out_ptr + row, idx)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
        BLOCK = triton.next_power_of_2(self.dim)
        _argmax_kernel[(x.shape[0],)](x, out, self.dim, BLOCK=BLOCK)
        return out
