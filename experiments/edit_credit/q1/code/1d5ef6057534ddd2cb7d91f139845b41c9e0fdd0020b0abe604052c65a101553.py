import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(x_ptr, bias_ptr, out_ptr,
                     N,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    # Row-wise "any nonzero" indicator (torch.any on a float tensor:
    # True iff any element != 0 -> 1, else 0). Counted as an exact fp32
    # integer 0..N; N is small enough to stay exact in fp32.
    acc = tl.zeros((), dtype=tl.float32)
    for off in range(0, N, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum((v != 0.0).to(tl.float32))
    # x = any_indicator + bias, then GELU in float32.
    # The reference nn.GELU / F.gelu default is the tanh approximation:
    #   gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    # tanh(u) is computed from exp via  t = 0.5 * exp(-2*|u|):
    #   tanh(u) = (|u| - t) / (1 + t) * sign(u)
    # so exp never receives a large positive argument (no overflow).
    b = tl.load(bias_ptr).to(tl.float32)
    xval = (acc > 0).to(tl.float32) + b
    inner = 0.7978845608028654 * (xval + 0.044715 * xval * xval * xval)
    au = tl.abs(inner)
    t = 0.5 * tl.math.exp(-2.0 * au)
    # inner = k * xval with k > 0, so sign(inner) == sign(xval).
    sgn = (xval > 0).to(tl.float32) - (xval < 0).to(tl.float32)
    tanh_u = ((au - t) / (1.0 + t)) * sgn
    y = 0.5 * xval * (1.0 + tanh_u)
    tl.store(out_ptr + row, y.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        B, N = x.shape
        # nn.GELU upcasts to float32 regardless of input dtype, so the
        # output must be float32 (not x.dtype) to match the reference.
        out = torch.empty((B, 1), dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 1024
        _any_gelu_kernel[(B,)](x, self.bias, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
