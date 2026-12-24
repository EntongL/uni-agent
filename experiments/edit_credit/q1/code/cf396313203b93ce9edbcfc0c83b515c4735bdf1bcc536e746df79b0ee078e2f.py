import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(x_ptr, y_ptr, cbuf_ptr, N,
                       BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    i = offs // N
    j = offs % N
    mask = offs < N * N
    xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
    yv = tl.load(y_ptr + offs, mask=mask, other=0.0)
    # mirror torch.triu(x, diagonal=1): keep x where i<j else +0.0
    triued = tl.where((i < j) & mask, xv, 0.0)
    cosv = tl.cos(yv)
    sinv = tl.sin(yv)
    # torch.polar(abs, angle): real = abs*cos(angle), imag = abs*sin(angle)
    re = triued * cosv
    im = triued * sinv
    # cbuf is the contiguous float view of a (N,N) complex tensor;
    # row-major flat element k has real at 2k and imag at 2k+1.
    base = 2 * offs
    tl.store(cbuf_ptr + base, re, mask=mask)
    tl.store(cbuf_ptr + base + 1, im, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super(ModelNew, self).__init__()
        self.size = size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.shape[0]
        total = N * N
        cdt = torch.complex128 if x.dtype == torch.float64 else torch.complex64
        # fresh contiguous complex buffer; the kernel writes real/imag halves
        # directly through its contiguous float view, and this exact tensor is
        # returned (no value-producing PyTorch op in the return path).
        out_c = torch.empty((N, N), dtype=cdt, device=x.device)
        cbuf = out_c.view(x.dtype)
        BLOCK_N = 64
        grid = (triton.cdiv(total, BLOCK_N),)
        _triu_polar_kernel[grid](x, y, cbuf, N, BLOCK_N=BLOCK_N)
        return out_c
