import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_softplus_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # softplus beta=1, threshold=20: for x>threshold => x, else log(1+exp(x))
    xk = tl.minimum(x, 20.0)
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(xk)))
    res = tl.sin(sp)
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sin_softplus_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
