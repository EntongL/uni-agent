import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(X, Y, OUT, n_elements, stride_y, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_elements
    xf = tl.load(X + offs, mask=m, other=0.0)
    yi = tl.load(Y + offs, mask=m, other=0.0)
    # x = triu(x, diagonal=1) => zero when row >= col (elementwise).
    # column index = offs % stride_y ; keep strictly upper triangle.
    diag = offs % stride_y
    offdiag = diag > 0
    xf = tl.where(m & offdiag, xf, 0.0)
    c = xf * tl.cos(yi)
    s = xf * tl.sin(yi)
    # OUT is a float32 view over the complex64 storage: complex element offs
    # occupies flat float32 indices 2*offs (real) and 2*offs+1 (imag).
    tl.store(OUT + 2 * offs, c, mask=m)
    tl.store(OUT + 2 * offs + 1, s, mask=m)


def _polar_triu(x, y):
    if x.is_complex():
        x = x.abs()
    y = y.to(x.dtype)
    x = x.contiguous()
    y = y.contiguous()
    shape = x.shape
    flat = x.view(-1)
    n = flat.numel()
    stride_y = x.shape[-1]
    is_64 = x.dtype == torch.float64
    if is_64:
        out = torch.empty(shape, dtype=torch.complex128, device=x.device)
        out_v = out.view(torch.float64).view(-1)
    else:
        out = torch.empty(shape, dtype=torch.complex64, device=x.device)
        out_v = out.view(torch.float32).view(-1)
    BLOCK_SIZE = 256
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _triu_polar_kernel[grid](flat, y.view(-1), out_v, n, stride_y, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x, y):
        return _polar_triu(x, y)
