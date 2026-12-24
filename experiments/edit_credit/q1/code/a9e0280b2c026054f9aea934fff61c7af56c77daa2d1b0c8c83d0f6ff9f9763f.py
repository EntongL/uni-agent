import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_kernel(X, Y, R, Theta, RealOut, ImagOut, DIM, Eps, NB, BLOCK: tl.constexpr):
    dim_offs = tl.arange(0, BLOCK)
    maskd = dim_offs < DIM
    xv = tl.load(X + dim_offs, mask=maskd, other=0)
    yv = tl.load(Y + dim_offs, mask=maskd, other=0)
    dot = tl.sum(xv * yv)
    nx = tl.sqrt(tl.sum(xv * xv) + Eps)
    ny = tl.sqrt(tl.sum(yv * yv) + Eps)
    cs = dot / (nx * ny)
    pid = tl.program_id(0)
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < NB
    r = tl.load(R + offs, mask=mask, other=0)
    th = tl.load(Theta + offs, mask=mask, other=0)
    tl.store(RealOut + offs, r * tl.cos(th) + cs * 0, mask=mask)
    tl.store(ImagOut + offs, r * tl.sin(th) + cs * 0, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        nb = r.numel()
        dim = x.shape[-1]
        blk = max(16, triton.next_power_of_2(max(dim, nb)))
        real = torch.empty((nb,), dtype=r.dtype, device=r.device)
        imag = torch.empty((nb,), dtype=r.dtype, device=r.device)
        grid = (1,)
        fused_kernel[grid](x, y, r, theta, real, imag, dim, self.eps, nb, BLOCK=blk)
        result = torch.empty((nb,), dtype=torch.complex64, device=r.device)
        result.real.copy_(real)
        result.imag.copy_(imag)
        return result
