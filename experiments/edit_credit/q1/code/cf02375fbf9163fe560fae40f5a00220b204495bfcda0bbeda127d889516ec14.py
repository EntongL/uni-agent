import torch
import triton
import triton.language as tl


@triton.jit
def _seg_sum_kernel(x_ptr, total_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(total_ptr, tl.sum(vals, axis=0))


@triton.jit
def _seg_scan_kernel(x_ptr, total_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
    total = tl.load(total_ptr)
    local = tl.cumsum(vals, axis=0)
    out = local - 1.0
    out = tl.where(offs >= n, total - 1.0, out)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x, dtype=self.dtype)
        total = torch.empty((1,), dtype=self.dtype, device=x.device)
        n = x.numel()
        block = 16
        while block < n:
            block <<= 1
        _seg_sum_kernel[(1,)](x, total, n, BLOCK=block)
        _seg_scan_kernel[(1,)](x, total, out, n, BLOCK=block)
        return out
