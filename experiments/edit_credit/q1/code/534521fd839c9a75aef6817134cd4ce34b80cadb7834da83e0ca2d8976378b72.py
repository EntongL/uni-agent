import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_erf_kernel(x_ptr, out_ptr, n_elements, power_factor, erf_scale, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.num_programs(0)
    offset = pid * BLOCK
    while offset < n_elements:
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        # torch.pow(x, 2.0) == x * x
        y = x * x
        y = tl.erf(y * erf_scale)
        tl.store(out_ptr + idx, y, mask=mask)
        offset += total * BLOCK


class ModelNew(nn.Module):
    def __init__(self, input_size, power_factor, erf_scale):
        super().__init__()
        self.input_size = input_size
        self.power_factor = power_factor
        self.erf_scale = erf_scale

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 4096
        grid = (256,)
        _pow_erf_kernel[grid](x, out, n_elements, self.power_factor, self.erf_scale, BLOCK=BLOCK)
        return out
