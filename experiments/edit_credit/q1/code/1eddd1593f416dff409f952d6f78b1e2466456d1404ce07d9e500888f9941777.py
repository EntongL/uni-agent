import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    vals = tl.load(x_ptr + offs, mask=mask, other=0)
    cum = tl.cumsum(vals, axis=0)
    tl.store(out_ptr + offs, cum - 1, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x, dtype=self.dtype)
        n = x.numel()
        BLOCK = max(16, triton.next_power_of_2(n))
        _cumsum_sub_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
