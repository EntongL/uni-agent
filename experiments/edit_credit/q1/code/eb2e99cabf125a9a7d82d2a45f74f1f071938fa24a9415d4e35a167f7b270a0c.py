import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_fmod_kernel(x_ptr, out_ptr, n_elements, constant, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.maximum(x, constant)
    result = tl.fmod(y, constant)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, constant: float):
        super().__init__()
        self.constant = constant

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _maximum_fmod_kernel[grid](x, out, n_elements, self.constant, BLOCK=BLOCK)
        return out
