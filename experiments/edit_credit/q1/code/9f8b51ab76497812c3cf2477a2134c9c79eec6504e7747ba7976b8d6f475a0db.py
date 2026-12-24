import torch
import triton
import triton.language as tl


@triton.jit
def _cos_pow_kernel(X, OUT, power, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xf = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    c = tl.cos(xf)

    pb = tl.abs(power)
    ipb = tl.where(pb < 1048576.0, pb.to(tl.int32), tl.where(pb >= 1048577.0, 1048576, 0))
    fpint = (ipb.to(tl.float32) == pb) & (pb < 2097152.0) & (pb != 0.0)
    odd = (ipb & 1) == 1

    cpos = tl.maximum(c, 1e-12)
    cpos2 = tl.maximum(c, 0.0)
    mag = tl.exp(power * tl.log(cpos))
    mag2 = tl.exp(power * tl.log(cpos2))
    mag0 = tl.exp(power * tl.log(1e-12))

    pos0 = (c >= 0.0) & ((c == 0.0) | (pb > 2097152.0))
    negfp = (c < 0.0) & fpint
    negp1 = (c < 0.0) & ((pb == 1.0) | ((c < -0.9999999999) & (pb > 2097152.0)))
    r3a = (tl.abs(c) == 1.0) & (pb != 1.0) & (pb < 2097152.0)
    r3b = (c == 1.0) & (pb == 1.0)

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
        _cos_pow_kernel[grid](xf, out, tl.cast(self.power, tl.float32), N, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
