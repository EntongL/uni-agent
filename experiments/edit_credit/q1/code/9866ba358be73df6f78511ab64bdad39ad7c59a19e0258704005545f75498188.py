import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deg2rad_kernel(degree_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    vals = tl.load(degree_ptr + offsets, mask=mask)
    # deg2rad: x * pi / 180
    result = vals * (3.14159265358979323846 / 180.0)
    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, isin_values, degree_values):
        super().__init__()
        self.input_shape = input_shape
        self.isin_values = nn.Parameter(torch.tensor(isin_values).to(torch.float32))
        self.degree_values = nn.Parameter(torch.tensor(degree_values).to(torch.float32))

    def forward(self, x):
        degree_values = self.degree_values
        n_elements = degree_values.numel()
        out = torch.empty_like(degree_values)
        BLOCK_SIZE = triton.next_power_of_2(max(n_elements, 1))
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _deg2rad_kernel[grid](degree_values, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
