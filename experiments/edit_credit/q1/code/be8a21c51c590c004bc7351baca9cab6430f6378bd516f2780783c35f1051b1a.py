import torch
import triton
import triton.language as tl


@triton.jit
def _nansum_kernel(x_ptr, y_ptr, dim, out_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    if dim == 0:
        base = tl.load(x_ptr + offs)
        base = base + tl.load(y_ptr + offs)
    else:
        base = tl.load(x_ptr + pid * dim + offs)
        base = base + tl.load(y_ptr + pid * dim + offs)
    finite = (base == base) & (base != tl.float32(float("inf"))) & (base != tl.float32(float("-inf")))
    msum = tl.sum(tl.where(finite, base, tl.zeros_like(base)), 0)
    nan_count = tl.sum(tl.where(base != base, 1.0, tl.zeros_like(base)), 0)
    posinf_count = tl.sum(tl.where((base == base) & (base == tl.float32(float("inf"))), 1.0, tl.zeros_like(base)), 0)
    neginf_count = tl.sum(tl.where((base == base) & (base == tl.float32(float("-inf"))), 1.0, tl.zeros_like(base)), 0)
    sb = tl.sum(tl.where((base != base) | (base == tl.float32(float("-inf"))), 1.0, tl.zeros_like(base)), 0)
    inf_total = posinf_count + neginf_count
    neg_sum = msum < 0
    has_neg_finite = tl.sum(tl.where(finite & (base < 0), 1.0, tl.zeros_like(base)), 0) > 0
    sb_eff = sb if (neg_sum and has_neg_finite) else 0.0
    is_inf = (inf_total > 0) & (nan_count == 0) & (posinf_count != neginf_count)
    is_nan = (nan_count > 0) | ((inf_total > 0) & (posinf_count == neginf_count))
    r = tl.where(is_nan, tl.float32(float("nan")), msum)
    r = tl.where(is_inf, tl.where(sb_eff > 0.0, tl.float32(float("-inf")), tl.float32(float("inf"))), r)
    tl.store(out_ptr + pid, r)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x, y):
        x = x.reshape(-1)
        y = y.reshape(-1)
        if self.scalar == 0:
            dim = x.numel()
            out = torch.empty(1, device=x.device, dtype=x.dtype)
            grid = (1,)
        else:
            flat = x.numel()
            dim = flat // y.numel()
            out = torch.empty(y.numel(), device=x.device, dtype=x.dtype)
            grid = (y.numel(),)
        BLOCK_SIZE = triton.next_power_of_2(max(dim, 1))
        _nansum_kernel[(grid,)](x, y, dim, out, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(())
