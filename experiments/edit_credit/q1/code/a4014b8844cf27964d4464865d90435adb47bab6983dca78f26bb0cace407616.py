import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sign_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    xt = tl.math.tanh(x)
    y = tl.math.copysign(1.0, xt)
    y = tl.where(xt == 0.0, 0.0, y)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_sign_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
