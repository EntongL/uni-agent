import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_maximum_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    xc = tl.ceil(x)
    # torch.maximum(ceil(x), 0.5): since ceil(x) is integer-valued,
    # result is max(xc, 0.5) = 0.5 when xc <= 0 else xc
    res = tl.maximum(xc, 0.5)
    tl.store(Y + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ceil_maximum_kernel[grid](x_flat, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
