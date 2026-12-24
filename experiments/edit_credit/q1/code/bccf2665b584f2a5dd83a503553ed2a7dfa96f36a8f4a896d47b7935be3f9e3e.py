import torch
import triton
import triton.language as tl


@triton.jit
def _ge_mul_kernel(X, OUT, threshold, multiplier, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < x_shape0
    v = tl.load(X + offs, mask=mask)
    result = (v >= threshold) * multiplier
    tl.store(OUT + offs, result, mask=mask)


# Triton kernels cannot read a tensor's total size directly from the JIT.
# We pass the flattened size via a small scalar buffer loaded by the kernel.
@triton.jit
def _ge_mul_flat_kernel(X, OUT, SIZE, threshold, multiplier, BLOCK: tl.constexpr):
    total = tl.load(SIZE)
    offs = tl.arange(0, BLOCK)
    mask = offs < total
    v = tl.load(X + offs, mask=mask)
    result = (v >= threshold) * multiplier
    tl.store(OUT + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold, multiplier):
        super(ModelNew, self).__init__()
        self.threshold = threshold
        self.multiplier = multiplier

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = triton.next_pow2(max(total, 1))
        # keep BLOCK sane for small inputs
        size_buf = torch.tensor([total], device=x.device, dtype=torch.int64)
        grid = (1,)
        _ge_mul_flat_kernel[grid](x, out, size_buf, self.threshold, self.multiplier, BLOCK=BLOCK)
        return out
