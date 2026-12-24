import torch
import triton
import triton.language as tl


@triton.jit
def _remlog1p_kernel(X, Y, DIVISOR, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask).to(tl.float32)
    # torch.remainder float32 semantics: x - d*floor(x/d), d promoted to f32
    dv = tl.full((), DIVISOR, dtype=tl.float32)
    q = tl.floor(x / dv)
    rem = x - q * dv  # f32 remainder in [0, d)
    # log1p(rem) == log(1 + rem), all f32 (Ascend HIVM lacks f32->f64 rint cast)
    one = tl.full((), 1.0, dtype=tl.float32)
    res = tl.log(one + rem)
    y = res.to(Y.dtype.element_ty)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor, base):
        super().__init__()
        self.input_size = input_size
        self.divisor = divisor
        self.base = base

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _remlog1p_kernel[grid](x, y, self.divisor, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
