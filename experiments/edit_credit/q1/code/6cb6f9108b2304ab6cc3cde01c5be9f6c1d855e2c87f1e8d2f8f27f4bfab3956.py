import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(x_ptr, y_ptr, out_ptr, N,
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
    # torch.polar(abs, angle) real = abs*cos(angle), imag = abs*sin(angle)
    re = triued * cosv
    im = triued * sinv
    tl.store(out_ptr + offs, re, mask=mask)
    tl.store(out_ptr + (N * N + offs), im, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super(ModelNew, self).__init__()
        self.size = size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.shape[0]
        total = N * N
        out = torch.empty((N, N, 2), dtype=x.dtype, device=x.device)
        BLOCK_N = 64
        grid = (triton.cdiv(total, BLOCK_N),)
        _triu_polar_kernel[grid](x, y, out, N, BLOCK_N=BLOCK_N)
        # (N,N,2) C-contig, last dim pairs (real, imag) -> complex tensor of same element type
        return torch.view_as_complex(out)
