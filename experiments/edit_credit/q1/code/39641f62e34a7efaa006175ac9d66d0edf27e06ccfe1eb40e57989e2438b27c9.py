import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_sqrt_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid0 = tl.program_id(0)
    offs = pid0 * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.sigmoid(x)
    x = tl.sqrt(x)
    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 256
        G = triton.cdiv(n, BLOCK_SIZE)
        _sigmoid_sqrt_kernel[(G,)](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
