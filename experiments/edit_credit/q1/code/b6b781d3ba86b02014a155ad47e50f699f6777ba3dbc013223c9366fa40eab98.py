import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # out_ptr points at a float32 buffer of shape (M, N, 2); element (i,j)
    # occupies out_ptr[i*N*2 + j*2 + 0] (real) and [... + 1] (imag).
    row = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    upper = offs > row
    sel = mask & upper
    x = tl.load(x_ptr + row * N + offs, mask=sel, other=0.0)
    ph = tl.load(y_ptr + row * N + offs, mask=sel, other=0.0)
    mag = tl.where(upper, x, 0.0)
    re = mag * tl.cos(ph)
    im = mag * tl.sin(ph)
    base = (row * N + offs) * 2
    tl.store(out_ptr + base, re, mask=mask)
    tl.store(out_ptr + base + 1, im, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super(ModelNew, self).__init__()
        self.size = size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.shape[-1]
        M = x.numel() // N
        buf = torch.empty((M, N, 2), dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 32
        grid = (M, triton.cdiv(N, BLOCK_SIZE))
        _triu_polar_kernel[(grid)](x, y, buf, N, BLOCK_SIZE)
        out = buf.view(torch.complex64)
        return out


def get_inputs():
    x = torch.randn(3, 3)
    y = torch.randn(3, 3)
    return [x, y]


def get_init_inputs():
    return [3]
