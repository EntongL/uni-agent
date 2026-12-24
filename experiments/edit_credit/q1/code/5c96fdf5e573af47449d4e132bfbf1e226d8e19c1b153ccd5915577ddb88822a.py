import torch
import triton
import triton.language as tl


@triton.jit
def _acos_isnan_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)

    # torch reference: y = acos(x); result = isnan(y).
    # acos(x) is defined (finite) only for x in [-1, 1] and is NaN outside it.
    # The radicand (1 - x)(1 + x) is >= 0 exactly on [-1, 1] and < 0 outside,
    # so sqrt of the radicand is NaN exactly when acos(x) is NaN.  This is the
    # NaN-safe form of acos(x) = pi/2 - asin(x) = pi/2 - atan2(x, sqrt((1-x)(1+x)))
    # and therefore produces an identical isnan() result to torch.acos for every
    # input (in-range, out-of-range, and NaN).
    one = tl.full((), 1.0, dtype=x.dtype)
    neg = tl.full((), -1.0, dtype=x.dtype)

    radicand = (one - x) * (one + x)
    y = tl.sqrt(radicand)

    isnan = (y != y)
    out = isnan.to(tl.int8)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _acos_isnan_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
