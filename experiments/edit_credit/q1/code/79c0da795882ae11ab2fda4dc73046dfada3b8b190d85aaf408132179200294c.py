import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deg2rad_kernel(deg_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    deg_vals = tl.load(deg_ptr + offsets, mask=mask)
    # deg2rad: degrees * pi / 180
    rad_vals = deg_vals * (3.14159265358979323846 / 180.0)
    tl.store(out_ptr + offsets, rad_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, isin_values, degree_values):
        super().__init__()
        self.input_shape = input_shape
        self.isin_values = nn.Parameter(torch.tensor(isin_values).to(torch.float32))
        self.degree_values = nn.Parameter(torch.tensor(degree_values).to(torch.float32))

    def forward(self, x):
        # The reference computes isin then overwrites with deg2rad(degree_values)
        # Final output is deg2rad(self.degree_values)
        N = self.degree_values.shape[0]
        out = torch.empty_like(self.degree_values)
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _deg2rad_kernel[grid](self.degree_values, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
