import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(xp, yp, outp, n, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(xp + row * n + offs, mask=mask)
    y = tl.load(yp + row * n + offs, mask=mask)
    colmask = (offs > row) & mask
    absx = tl.abs(x)
    cmask = colmask.to(tl.float32)
    real = cmask * absx * tl.cos(y)
    imag = cmask * absx * tl.sin(y)
    # outp points at the float32 view of a complex64 tensor; interleaved [re, im]
    o = outp + row * n * 2 + offs * 2
    tl.store(o, real, mask=mask)
    tl.store(o + 1, imag, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x, y):
        n = x.shape[-1]
        out = torch.empty(x.shape, dtype=torch.complex64)
        out_f32 = out.view(torch.float32)
        _triu_polar_kernel[(n,)](x, y, out_f32, n, BLOCK_SIZE=triton.next_power_of_2(n))
        return out
