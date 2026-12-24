import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _deg2rad_kernel(deg_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elem
    deg = tl.load(deg_ptr + offsets, mask=mask)
    # deg2rad: degrees * pi / 180
    rad = deg * (3.141592653589793 / 180.0)
    tl.store(out_ptr + offsets, rad, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, isin_values, degree_values):
        super().__init__()
        self.input_shape = input_shape
        self.isin_values = nn.Parameter(torch.tensor(isin_values).to(torch.float32))
        self.degree_values = nn.Parameter(torch.tensor(degree_values).to(torch.float32))

    def forward(self, x):
        deg = self.degree_values
        n_elem = deg.numel()
        out = torch.empty_like(deg, dtype=torch.float32)
        BLOCK_SIZE = 16
        n_prog = triton.cdiv(n_elem, BLOCK_SIZE)
        _deg2rad_kernel[(n_prog,)](deg, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
