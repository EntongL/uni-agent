import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deg2rad_kernel(deg_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    deg = tl.load(deg_ptr + offs, mask=mask)
    rad = deg * (3.14159265358979323846 / 180.0)
    tl.store(out_ptr + offs, rad, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, isin_values, degree_values):
        super().__init__()
        self.input_shape = input_shape
        self.isin_values = nn.Parameter(torch.tensor(isin_values).to(torch.float32))
        self.degree_values = nn.Parameter(torch.tensor(degree_values).to(torch.float32))

    def forward(self, x):
        deg = self.degree_values
        N = deg.numel()
        out = torch.empty_like(deg)
        BLOCK_SIZE = 16
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _deg2rad_kernel[grid](deg, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
