import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_sign_kernel(X, OUT, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elem
    x = tl.load(X + offsets, mask=mask)
    y = tl.log(x + 1.0)
    s = tl.where(y > 0, 1.0, tl.where(y < 0, -1.0, 0.0))
    tl.store(OUT + offsets, s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _log1p_sign_kernel[grid](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
