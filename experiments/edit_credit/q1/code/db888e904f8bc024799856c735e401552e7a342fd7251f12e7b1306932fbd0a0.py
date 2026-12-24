import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deg2rad_kernel(DEG_PTR, OUT_PTR, N_ELEMS, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N_ELEMS
    deg_vals = tl.load(DEG_PTR + offsets, mask=mask)
    # deg2rad: multiply by pi / 180
    rad_vals = deg_vals * (3.14159265358979323846 / 180.0)
    tl.store(OUT_PTR + offsets, rad_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, isin_values, degree_values):
        super().__init__()
        self.input_shape = input_shape
        self.isin_values = nn.Parameter(torch.tensor(isin_values).to(torch.float32))
        self.degree_values = nn.Parameter(torch.tensor(degree_values).to(torch.float32))

    def forward(self, x):
        # The reference computes isin then overwrites with deg2rad(degree_values)
        # Final output is deg2rad(self.degree_values)
        deg_vals = self.degree_values
        n_elems = deg_vals.numel()
        out = torch.empty_like(deg_vals)
        BLOCK_SIZE = triton.next_power_of_2(max(n_elems, 1))
        grid = (triton.cdiv(n_elems, BLOCK_SIZE),)
        _deg2rad_kernel[grid](deg_vals, out, n_elems, BLOCK_SIZE=BLOCK_SIZE)
        return out
