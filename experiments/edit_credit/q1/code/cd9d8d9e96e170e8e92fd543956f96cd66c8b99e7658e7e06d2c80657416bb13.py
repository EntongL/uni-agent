import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_log_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # reference: x = torch.log(torch.sqrt(x))
    sqrt_x = tl.sqrt(x)
    y = tl.log(sqrt_x)
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        _sqrt_log_kernel[(triton.cdiv(n_elements, BLOCK_SIZE),)](
            x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE
        )
        return y
