import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _any_nonzero_kernel(x_ptr, out_ptr,
                        N,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    # Row-wise "any nonzero" indicator (torch.any semantics on a float tensor:
    # True if any element != 0). Accumulated as an exact integer 0..N in fp32.
    acc = tl.zeros((), dtype=tl.float32)
    for off in range(0, N, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        v = tl.load(base + idx, mask=mask, other=0.0)
        acc += tl.sum((v != 0.0).to(tl.float32))
    tl.store(out_ptr + row, (acc > 0).to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        B, N = x.shape
        acc = torch.empty((B, 1), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1024
        _any_nonzero_kernel[(B,)](x, acc, N, BLOCK_SIZE=BLOCK_SIZE)
        x = acc + self.bias
        x = self.gelu(x)
        return x
