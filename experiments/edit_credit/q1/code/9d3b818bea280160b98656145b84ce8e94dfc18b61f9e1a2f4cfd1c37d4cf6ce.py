import torch
import triton
import triton.language as tl


@triton.jit
def _remlog1p_kernel(X, Y, DIVISOR, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # Match torch.remainder float32 semantics: x - d*floor(x/d), d promoted to x dtype
    dv = tl.full((), DIVISOR, dtype=x.dtype)
    xf = x.to(tl.float32)
    q = tl.floor(xf / dv)
    rem_f32 = xf - q * dv  # float32 remainder, matches torch.remainder output dtype/value
    # log1p(rem) computed accurately in float64 then rounded to output dtype
    rem64 = rem_f32.to(tl.float64)
    one64 = tl.full((), 1.0, dtype=tl.float64)
    res64 = tl.log(one64 + rem64)
    y = res64.to(Y.dtype.element_ty)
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
