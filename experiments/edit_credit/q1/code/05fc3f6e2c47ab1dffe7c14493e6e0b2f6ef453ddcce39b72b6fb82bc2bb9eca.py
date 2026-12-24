import torch
import triton
import triton.language as tl


@triton.jit
def _cos_pow_kernel(X, OUT, power, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xf = tl.load(X + offs, mask=mask, other=0.0).to(tl.float64)
    c = tl.cos(xf)
    p = power.to(tl.float64)
    pf = tl.abs(p)
    ipf = tl.where(pf < 1048576.0, pf.to(tl.int64), 0)
    fpint = (ipf.to(tl.float64) == pf) & (pf < 2097152.0) & (pf != 0.0)
    odd = (ipf & 1) == 1
    cb = tl.abs(c)
    negfp = (c < 0.0) & fpint
    negp1 = (c < 0.0) & ((pf == 1.0) | (cb < 0.9999999999))
    r3a = (cb == 1.0) & (pf != 1.0) & (pf < 2097152.0)
    r3b = (c == 1.0) & (pf == 1.0)
    cpos = tl.maximum(c, 1e-300)
    cpos2 = tl.maximum(c, 0.0)
    mag = tl.exp(p * tl.log(cpos))
    mag2 = tl.exp(p * tl.log(cpos2))
    mag0 = tl.exp(p * tl.log(1e-300))
    pos0 = (c >= 0.0) & ((c == 0.0) | (pf > 2097152.0))
    r = tl.where(pos0, 0.0, mag)
    r = tl.where(negfp, tl.where(odd, mag, mag2), r)
    r = tl.where(negp1, tl.where(c < 0.0, mag0, 0.0), r)
    r = tl.where(r3a, tl.where(c < 0.0, -1.0, 1.0), r)
    r = tl.where(r3b, 1.0, r)
    tl.store(OUT + offs, r.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power: float):
        super().__init__()
        self.power = float(power)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.contiguous().view(-1)
        out = torch.empty(xf.shape, dtype=xf.dtype, device=xf.device)
        N = xf.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _cos_pow_kernel[grid](xf, out, self.power, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
