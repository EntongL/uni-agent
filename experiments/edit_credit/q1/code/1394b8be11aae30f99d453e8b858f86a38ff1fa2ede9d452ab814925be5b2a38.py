import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_exp_kernel(X, OUT, n, BLOCK_SIZE: tl.constexpr):
    base = tl.arange(0, BLOCK_SIZE)
    mask = base < n
    x = tl.load(X + base, mask=mask)
    y = tl.exp(tl.log(x))
    tl.store(OUT + base, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 256
        grid = triton.cdiv(n, BLOCK_SIZE)
        _log_exp_kernel[(grid,)](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
