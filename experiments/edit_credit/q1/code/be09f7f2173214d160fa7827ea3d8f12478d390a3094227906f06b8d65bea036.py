import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_any_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # inclusive cumsum along the reduced dim
    c = tl.cumsum(x, axis=0)
    # any: is any element of the cumsum nonzero
    result = tl.max((c != 0).to(tl.int32), axis=0)
    tl.store(out_ptr, result.to(out_ptr.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        shape[self.dim] = 1
        out = torch.empty(shape, dtype=torch.bool, device=x.device)
        n = x.shape[self.dim]
        BLOCK = triton.next_power_of_2(n)
        _cumsum_any_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
