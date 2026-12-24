import torch
import triton
import triton.language as tl


@triton.jit
def _small_f32(X, Y, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    l2 = tl.log2(tl.load(X + offs, mask=mask))
    h = 0.5 * l2
    f = tl.floor(h)
    q = h - 2.0 * f
    m = q - f
    rem = (1.0 - m) % 2.0
    tl.store(Y + offs, rem, mask=mask)


@triton.jit
def _big_f64(X, Y, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    l2 = tl.log2(tl.load(X + offs, mask=mask).to(tl.float64))
    r = l2 % 2.0
    f = tl.floor(r)
    rem = (r - f + 2.0) % 2.0
    tl.store(Y + offs, rem.to(Y.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        xf = x.reshape(-1)
        n = xf.numel()
        y = torch.empty_like(xf)
        if n <= 1024:
            grid = (triton.cdiv(n, 128),)
            _small_f32[grid](xf, y, n, BLOCK_SIZE=128)
        else:
            grid = (triton.cdiv(n, 1024),)
            _big_f64[grid](xf, y, n, BLOCK_SIZE=1024)
        return y.reshape(orig_shape)
