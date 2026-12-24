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
    # Accumulate the "any nonzero" indicator in fp16 to mirror the reference
    # rounding path (torch.any -> bool -> fp16 add -> fp16 GELU).
    acc = tl.zeros((), dtype=tl.float16)
    for off in range(0, N, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        v = tl.load(base + idx, mask=mask, other=0.0)
        ind = tl.where(v != 0.0, 1.0, 0.0).to(tl.float16)
        acc += tl.sum(ind)
    b = tl.load(bias_ptr)
    xval = acc + b
    # GELU (erf): 0.5 * x * (1 + erf(x / sqrt(2)))
    c = 0.5 * tl.sqrt(2.0)
    y = 0.5 * xval * (1.0 + tl.math.erf(xval * c))
    tl.store(out_ptr + row, y.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        B, N = x.shape
        out = torch.empty((B, 1), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1024
        _any_gelu_kernel[(B,)](x, self.bias, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
