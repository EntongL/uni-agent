import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(X, Y, OUT, R, C, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    r = offs // C
    c = offs % C
    mask = offs < R * C
    xv = tl.load(X + offs, mask=mask)
    pv = tl.load(Y + offs, mask=mask)
    triu_mask = (r < c) & mask
    xv = tl.where(triu_mask, xv, 0.0)
    real = xv * tl.cos(pv)
    imag = xv * tl.sin(pv)
    tl.store(OUT + 2 * offs, real, mask=mask)
    tl.store(OUT + 2 * offs + 1, imag, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        R, C = x.shape
        N = R * C
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        out = torch.empty((R, C, 2), device=x.device, dtype=x.dtype)
        _triu_polar_kernel[grid](x, y, out, R, C, BLOCK_SIZE=BLOCK_SIZE)
        cflat = torch.empty((N,), device=x.device, dtype=torch.complex64)
        cview = cflat.view(torch.float32).view(N, 2)
        cview[:, 0].copy_(out[:, :, 0].reshape(N))
        cview[:, 1].copy_(out[:, :, 1].reshape(N))
        return cflat.view(R, C)
