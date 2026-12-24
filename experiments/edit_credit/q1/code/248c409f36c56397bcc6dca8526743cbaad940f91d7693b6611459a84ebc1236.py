import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_neg_kernel(x_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # out = ReLU(-x) = max(0, -x) = -min(0, x)
    y = tl.maximum(-x, tl.zeros_like(x))
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _relu_neg_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y.view(orig_shape)
