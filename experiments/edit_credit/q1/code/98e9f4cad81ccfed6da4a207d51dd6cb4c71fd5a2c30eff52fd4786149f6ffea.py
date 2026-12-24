import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deg2rad_kernel(DegIn, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    deg = tl.load(DegIn + offsets, mask=mask)
    # deg2rad: x * pi / 180
    rad = deg * (3.14159265358979323846 / 180.0)
    tl.store(Out + offsets, rad, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, isin_values, degree_values):
        super().__init__()
        self.input_shape = input_shape
        self.isin_values = nn.Parameter(torch.tensor(isin_values).to(torch.float32))
        self.degree_values = nn.Parameter(torch.tensor(degree_values).to(torch.float32))

    def forward(self, x):
        deg = self.degree_values
        N = deg.numel()
        out = torch.empty_like(deg, dtype=torch.float32)
        BLOCK_SIZE = triton.next_power_of_2(max(N, 1))
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _deg2rad_kernel[grid](deg, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
