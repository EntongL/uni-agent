import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_argmax_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # Single program: reduce the whole tensor to its product, then argmax
    # over a single-element tensor (always index 0).
    acc = tl.full([1], 1.0, dtype=x_ptr.dtype.element_ty)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        vals = tl.load(x_ptr + offs, mask=mask, other=1.0)
        acc *= tl.prod(vals)
    # torch.prod returns a 0-dim tensor; torch.argmax of a 0-dim tensor is 0.
    tl.store(out_ptr, 0)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((), dtype=torch.int64, device=x.device)
        n = x.numel()
        _prod_argmax_kernel[(1,)](x, out, n, BLOCK=1024)
        return out
