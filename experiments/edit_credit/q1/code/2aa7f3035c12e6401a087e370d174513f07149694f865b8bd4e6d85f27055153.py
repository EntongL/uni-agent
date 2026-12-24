import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as tld


@triton.jit
def _expm1_erf_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    e = tld.expm1(x)
    r = tld.erf(e)
    tl.store(OUT + offsets, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE: tl.constexpr = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _expm1_erf_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
