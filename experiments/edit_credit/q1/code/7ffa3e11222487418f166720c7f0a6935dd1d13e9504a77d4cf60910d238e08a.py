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
    vals = tl.load(deg_ptr + offsets, mask=mask)
    # deg2rad: multiply by pi / 180
    result = vals * (3.14159265358979323846 / 180.0)
    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, isin_values, degree_values):
        super().__init__()
        self.input_shape = input_shape
        self.isin_values = nn.Parameter(torch.tensor(isin_values).to(torch.float32))
        self.degree_values = nn.Parameter(torch.tensor(degree_values).to(torch.float32))

    def forward(self, x):
        # The reference does:
        #   x = torch.isin(x, self.isin_values)   # dead code, overwritten
        #   x = torch.deg2rad(self.degree_values)
        #   return x
        # So the output is simply deg2rad(self.degree_values)
        deg_vals = self.degree_values
        N = deg_vals.numel()
        out = torch.empty_like(deg_vals)
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _deg2rad_kernel[grid](deg_vals, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
