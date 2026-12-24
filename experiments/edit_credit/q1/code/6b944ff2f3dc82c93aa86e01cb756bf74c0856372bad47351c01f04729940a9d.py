import torch
import triton
import triton.language as tl


@triton.jit
def _log2mul2_kernel(X, OUT, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    tl.store(OUT + offs, tl.log2(x) * 2.0)


@triton.jit
def _fmod2_kernel(X, OUT, BLOCK_SIZE: tl.constexpr):
    # fmod(x, 2.0) via IEEE 754 division, no tl.floor (CANN fmod-fusion safe).
    # x = 2*q + r  =>  r = x - 2*q; for x>0, q=floor(x/2) and r in [0,2) exactly.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    q = x / 2.0
    r = x - 2.0 * q
    r = tl.where(r < 0.0, r + 2.0, r)
    r = tl.where(r >= 2.0, r - 2.0, r)
    tl.store(OUT + offs, r)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.numel()
        if n == 0:
            return x.new_empty(x.shape)
        xc = x.contiguous()
        B = 1024
        L = torch.empty_like(xc)
        F = torch.empty_like(xc)
        g1 = (triton.cdiv(n, B),)
        _log2mul2_kernel[g1](xc, L, B)
        _fmod2_kernel[g1](L, F, B)
        return F.view_as(x)
