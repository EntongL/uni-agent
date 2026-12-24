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
    # x = any + bias, then GELU (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    b = tl.load(bias_ptr).to(tl.float32)
    xval = (acc > 0).to(tl.float32) + b
    c = 0.5 * tl.sqrt(2.0)
    y = 0.5 * xval * (1.0 + tl.erf(xval * c))
    tl.store(out_ptr + row, y.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        B, N = x.shape
        out = torch.empty((B, 1), dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 1024
        _any_gelu_kernel[(B,)](x, self.bias, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
