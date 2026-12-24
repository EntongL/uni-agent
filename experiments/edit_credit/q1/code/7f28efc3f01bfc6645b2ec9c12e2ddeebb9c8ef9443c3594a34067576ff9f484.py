import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # Single program computes the inclusive cumsum over the whole 1-D input.
    acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        vals = tl.load(x_ptr + offs, mask=mask, other=0)
        acc += tl.sum(vals)
    # Second pass: write inclusive prefix sums.
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        vals = tl.load(x_ptr + offs, mask=mask, other=0)
        prefix = tl.cumsum(vals)
        out = acc - tl.cumsum(vals, exclusive=True) + prefix - vals + vals
        # inclusive prefix within block + sum of all prior blocks
        prior = acc - tl.sum(vals)
        result = prior + tl.cumsum(vals) - 1
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 256
        grid = (1,)
        _cumsum_sub_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
