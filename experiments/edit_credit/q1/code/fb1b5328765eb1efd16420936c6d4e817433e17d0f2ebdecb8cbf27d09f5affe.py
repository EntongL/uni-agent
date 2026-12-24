import torch
import triton
import triton.language as tl


@triton.jit
def _rem2_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # remainder(log2(x), 2) computed in fp32.
    #   k  = floor(log2(x))         exact integer
    #   p  = exp2(k)                exact power of 2
    #   lg = k + (log2(x/p) - floor(log2(x/p)))   integer+fractional via float
    # The fp32 log2 fractional term stays in [0,1) and is subtracted only to
    # cancel its floor, keeping it clear of the +/-0.5 rem2 branch where a 1-ulp
    # fp32-log2 misround (e.g. log2(20)=3.3219281 vs 3.32192809438705) would flip
    # the half-sign and drop the result by exactly 0.5.  x/p is normal for every
    # representable positive x (down to the min subnormal), so lg is exact.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_elements
    xf = tl.load(x_ptr + offs, mask=m, other=1.0).to(tl.float32)
    xf = tl.where(xf > 0.0, xf, 1.0)
    k = tl.floor(tl.log2(xf))
    p = tl.exp2(k)
    r = xf / p
    lg = k + (tl.log2(r) - tl.floor(tl.log2(r)))
    fl = tl.floor(lg * 2.0) * 0.5
    out = lg - fl
    tl.store(y_ptr + offs, out.to(y_ptr.dtype.element_ty), mask=m)


def _launch(x):
    # contiguous, element-aligned, same-dtype flat view -> one masked Triton pass
    xc = x.contiguous()
    xf = xc.view(-1)
    n = xf.numel()
    if n == 0:
        return x.clone()
    xf = xf.to(xc.dtype)
    y = torch.empty_like(xf)
    bs = 128
    grid = triton.cdiv(n, bs)
    _rem2_kernel[(grid,)](xf, y, n, BLOCK_SIZE=bs)
    return y.view(xc.shape)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _launch(x)
