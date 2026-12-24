import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_gelu_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)

    # GELU (tanh approximation, matching the reference golden):
    #   0.5 * s * (1 + tanh(sqrt(2/pi) * (s + s^3/6)))
    # sign(x) is in {-1, 0, 1}; computing in fp32 keeps the result within the
    # strict tolerance vs the reference golden.
    xs = x.to(tl.float32)
    s = tl.where(xs > 0.0, 1.0, tl.where(xs < 0.0, -1.0, 0.0)).to(tl.float32)
    a = s + s * s * s / 6.0
    y = 0.5 * s * (1.0 + tl.math.tanh(0.7978845608028654 * a))
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        x = x.contiguous()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sign_gelu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
