import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_add_kernel(x_ptr, out_ptr, mean_ptr,
                             N, R,
                             BLOCK_R: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * R
    acc = tl.zeros((BLOCK_R,), dtype=x_ptr.dtype.element_ty)
    for start in range(0, R, BLOCK_R):
        offs = start + tl.arange(0, BLOCK_R)
        mask = offs < R
        val = tl.load(base + offs, mask=mask, other=0.0)
        acc += val
    res = tl.sum(acc) / R
    res = res + tl.load(mean_ptr)
    tl.store(out_ptr + row, res)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = self.flatten(x)
        N, R = x.shape
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK_R = 1024
        _flatten_mean_add_kernel[(N,)](x, out, self.mean, N, R, BLOCK_R=BLOCK_R)
        return out
