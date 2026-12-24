import torch
import triton
import triton.language as tl


@triton.jit
def _round_sinc_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    xr = tl.round(x)
    pi_xr = 3.141592653589793 * xr
    # sinc(x) = sin(pi*x)/(pi*x), with sinc(0)=1
    num = tl.sin(pi_xr)
    # handle division by zero where pi_xr == 0
    safe_den = tl.where(pi_xr == 0, 1.0, pi_xr)
    res = num / safe_den
    res = tl.where(pi_xr == 0, 1.0, res)
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _round_sinc_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
