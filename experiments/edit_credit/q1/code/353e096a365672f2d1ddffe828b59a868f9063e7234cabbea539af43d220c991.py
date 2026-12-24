import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, scalar, n_elements, BLOCK: tl.constexpr):
    # single program handles the whole flattened tensor
    offs = tl.arange(0, BLOCK)
    mask = offs < n_elements
    vals = tl.load(x_ptr + offs, mask=mask) + scalar
    # sort the loaded values ascending
    vals = tl.sort(vals)
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        # next power of two >= n
        BLOCK = 1
        while BLOCK < n:
            BLOCK *= 2
        _add_sort_kernel[(1,)](x, out, self.scalar, n, BLOCK=BLOCK)
        return out
