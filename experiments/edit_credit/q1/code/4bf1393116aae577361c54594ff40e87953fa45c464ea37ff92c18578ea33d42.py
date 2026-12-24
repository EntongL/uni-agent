import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_max_kernel(x_ptr, y_ptr, out_ptr,
                        N,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    ys = tl.sigmoid(y)
    res = tl.maximum(x, ys)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sigmoid_max_kernel[grid](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
