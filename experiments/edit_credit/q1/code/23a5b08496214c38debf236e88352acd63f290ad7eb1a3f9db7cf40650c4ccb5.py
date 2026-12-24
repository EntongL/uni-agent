import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_maximum_kernel(X, Y, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)
    y_sigmoid = tl.sigmoid(y)
    result = tl.maximum(x, y_sigmoid)
    tl.store(OUT + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_flat = x.contiguous()
        y_flat = y.contiguous()
        n_elements = x_flat.numel()
        out = torch.empty_like(x_flat)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_maximum_kernel[grid](x_flat, y_flat, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        return out.view_as(x)
