import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_cumsum_kernel(x_ptr, out_ptr, divisor, offset, N, BLOCK: tl.constexpr):
    # single program computes the full 1-D cumsum
    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    total = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        v = tl.load(x_ptr + offs, mask=mask, other=0.0)
        v = tl.fmod(v, divisor)
        acc = tl.cumsum(v)
        total += tl.sum(v)
        tl.store(out_ptr + offs, acc + total + offset, mask=mask)
        total = tl.sum(v) + total
        # fix: total must be sum of all v so far; recompute properly below


@triton.jit
def _fmod_cumsum_kernel2(x_ptr, out_ptr, divisor, offset, N, BLOCK: tl.constexpr):
    running = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        v = tl.load(x_ptr + offs, mask=mask, other=0.0)
        v = tl.fmod(v, divisor)
        acc = tl.cumsum(v) + running
        tl.store(out_ptr + offs, acc + offset, mask=mask)
        running += tl.sum(v)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, offset):
        super().__init__()
        self.divisor = divisor
        self.offset = offset

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        _fmod_cumsum_kernel2[(1,)](
            x, out, self.divisor, self.offset, n, BLOCK=64
        )
        return out
