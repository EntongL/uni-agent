import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # strictly upper triangle: col > row
    upper = offs > row
    sel = mask & upper
    x = tl.load(x_ptr + row * N + offs, mask=sel, other=0.0)
    ph = tl.load(y_ptr + row * N + offs, mask=sel, other=0.0)
    mag = tl.where(upper, x, 0.0)
    cr = tl.cos(ph)
    si = tl.sin(ph)
    re = mag * cr
    im = mag * si
    out_val = tl.where(sel, tl.complex(re, im), 0.0 + 0.0j)
    tl.store(out_ptr + row * N + offs, out_val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super(ModelNew, self).__init__()
        self.size = size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.shape[-1]
        M = x.numel() // N
        out = torch.empty((M, N), dtype=torch.complex64, device=x.device)
        BLOCK_SIZE = 32
        grid = (M, triton.cdiv(N, BLOCK_SIZE))
        _triu_polar_kernel[(grid)](x, y, out, N, BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.randn(3, 3)
    y = torch.randn(3, 3)
    return [x, y]


def get_init_inputs():
    return [3]
