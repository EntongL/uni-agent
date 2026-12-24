import torch
import triton
import triton.language as tl


@triton.jit
def _acos_isnan_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)

    # acos via identity acos(x) = pi/2 - asin(x); asin(x) = atan2(x, sqrt(1 - x^2))
    # The sqrt(1 - x^2) branch yields NaN for |x| > 1, so acos is NaN there,
    # matching torch.acos. NaN inputs also propagate through to NaN.
    x2 = x * x
    one = tl.full((), 1.0, dtype=x.dtype)
    pi_half = tl.full((), 1.5707963267948966, dtype=x.dtype)
    t = tl.sqrt(one - x2)
    a = tl.atan2(x, t)
    y = pi_half - a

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
