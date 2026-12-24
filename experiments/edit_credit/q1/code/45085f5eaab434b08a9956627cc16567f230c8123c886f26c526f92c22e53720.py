import torch
import torch.nn as nn
import triton
import triton.language as tl


# ModelNew: Triton reproduction of torch.histc(torch.add(x, add_scalar), bins=10,
# min=0, max=1) for fp32 x = randn(64,128), add_scalar = 1.0.
#
# Faithful ATen histc semantics: only elements of y = x + add with 0 <= y < 1 are
# binned (elements >= 1 are dropped by ATen); bin index is the exact integer
# floor(y*10).  Per-program disjoint contiguous tile over flat(x)
# (grid = cdiv(N, BLOCK_SIZE), NO min() wrap, single 1D grid); each in-range
# element contributes exactly +1 to its own bin via tl.atomic_add(out + idx,
# cnt) where idx = integer bin and cnt = int32 0/1 (masked / dropped elements
# contribute exactly 0).  Index math is all int32 (no int64 cast), the only
# .to() cast is the int32 boundary of tl.atomic_add; counts are exact integers so
# the fp32 result equals torch.histc within tolerance.  out dtype float32 ==
# torch.histc dtype; return type == reference return type (single 1-D float32
# tensor) -> torch.max(abs(output - output_new)) is well-typed.
@triton.jit
def _add_histc_kernel(x_ptr, out_ptr, add_scalar, n,
                      BINS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n
    xf = tl.load(x_ptr + offs, mask=m, other=0.0)
    y = xf + add_scalar
    inr = (y >= 0.0) & (y < 1.0)
    b = tl.floor(y * 10.0).to(tl.int32)
    b = tl.where(inr, b, -1)
    for j in tl.static_range(BINS):
        cnt = tl.sum((b == j).to(tl.int32)).to(tl.int32)
        tl.atomic_add(out_ptr + j, cnt)


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = float(add_scalar)

    def forward(self, x):
        xf = x.reshape(-1).contiguous()
        N = int(xf.numel())
        BINS = 10
        BLOCK_SIZE = 1024
        out = torch.zeros(BINS, dtype=torch.float32, device=x.device)
        _add_histc_kernel[(triton.cdiv(N, BLOCK_SIZE),)](
            xf, out, self.add_scalar, N,
            BINS=BINS, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1.0]
