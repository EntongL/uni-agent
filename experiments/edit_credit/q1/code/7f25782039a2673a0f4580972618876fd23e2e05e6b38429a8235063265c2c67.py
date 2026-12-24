import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_exp_complex64_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    xv = tl.load(x_ptr + offs, mask=mask)
    re = xv.real
    im = xv.imag
    mag = tl.sqrt(re * re + im * im)
    res = tl.exp(mag)
    tl.store(out_ptr + offs, res, mask=mask)


def _forward(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    n = out.numel()
    if n == 0:
        return out
    BLOCK_SIZE = 256
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _abs_exp_complex64_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _forward(x)
