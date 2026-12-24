import torch
import triton
import triton.language as tl


@triton.jit
def _rem2_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_elements
    xf = tl.load(x_ptr + offs, mask=m, other=1.0).to(tl.float32)
    xf = tl.where(xf > 0.0, xf, 0.0)
    e1 = tl.floor(tl.log2(xf))
    y1 = tl.exp2(e1)
    xg = xf / y1
    lg = e1 + (tl.log2(xg) - tl.floor(tl.log2(xg)))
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
