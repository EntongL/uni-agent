import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_any_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # inclusive cumsum along the (single) dim
    c = tl.cumsum(x, axis=0)
    # any: nonzero after cumsum
    result = (c != 0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.shape[self.dim]
        BLOCK = triton.next_power_of_2(n)
        _cumsum_any_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
