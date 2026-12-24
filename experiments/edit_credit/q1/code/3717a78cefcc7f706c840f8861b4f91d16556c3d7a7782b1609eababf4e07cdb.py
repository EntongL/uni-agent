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
    triu_mask = (i < j) & mask
    xv = tl.where(triu_mask, xv, 0.0)
    cosv = tl.cos(yv)
    sinv = tl.sin(yv)
    re = xv * cosv
    im = xv * sinv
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
        # Build complex view: complex64 for float32, complex128 for float64
        complex_dtype = torch.complex128 if x.dtype == torch.float64 else torch.complex64
        # view as complex requires contiguous real/imag; out is (N,N,2) C-contig -> last dim pairs
        complex_out = torch.view_as_complex(out)  # shape (N, N)
        return complex_out.to(complex_dtype)
