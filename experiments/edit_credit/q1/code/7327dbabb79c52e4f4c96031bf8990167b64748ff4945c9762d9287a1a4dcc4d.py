import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sub_tanh_kernel(x_ptr, out_ptr, n_elements, sub_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x - sub_value)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, sub_value: float):
        super().__init__()
        self.sub_value = sub_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _sub_tanh_kernel[grid](x, out, n_elements, self.sub_value, BLOCK=BLOCK)
        return out
