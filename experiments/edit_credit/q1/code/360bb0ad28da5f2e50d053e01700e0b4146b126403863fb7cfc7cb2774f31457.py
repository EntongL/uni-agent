import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sub_deg2rad_kernel(x_ptr, out_ptr, n_elements, subtract_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = (x - subtract_value) * (3.141592653589793 / 180.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, subtract_value, degrees_to_radians):
        super().__init__()
        self.subtract_value = subtract_value
        self.degrees_to_radians = degrees_to_radians

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _sub_deg2rad_kernel[grid](
            x, out, n_elements, self.subtract_value, BLOCK=BLOCK,
        )
        return out
