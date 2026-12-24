import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_maximum_kernel(X, Y, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)
    y_sigmoid = tl.sigmoid(y)
    res = tl.maximum(x, y_sigmoid)
    tl.store(Out + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        x_c = x.contiguous()
        y_c = y.contiguous()
        out_c = out.view_as(x_c)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_maximum_kernel[grid](x_c, y_c, out_c, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
