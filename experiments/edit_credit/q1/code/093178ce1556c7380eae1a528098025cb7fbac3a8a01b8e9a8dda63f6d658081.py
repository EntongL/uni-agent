import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_exp_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    e = tl.exp(x)
    r = tl.log(e)
    tl.store(Y + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        n_elements = int(x.numel())
        BLOCK_SIZE = 1024
        grid = (int(triton.cdiv(n_elements, BLOCK_SIZE)),)
        _log_exp_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
