import torch
import triton
import triton.language as tl


@triton.jit
def _add_scalar_kernel(x_ptr, out_ptr, n, scalar, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + scalar, mask=mask)


@triton.jit
def _scatter_kernel(uniq_ptr, idx_ptr, out_ptr, n, M: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    # rank = number of unique values strictly smaller than this element's value
    bkt = tl.searchsorted(uniq_ptr, idx_ptr + offs, side="right", sorted=True, mask=mask)
    bkt = tl.minimum(bkt, M - 1)
    v = tl.load(uniq_ptr + bkt, mask=mask, other=0.0)
    tl.store(out_ptr + offs, v, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        flat = x.reshape(-1)
        add_out = torch.empty_like(flat)
        sorted_out = torch.empty_like(flat)

        BLOCK = 1024
        grid = triton.cdiv(n, BLOCK)
        _add_scalar_kernel[(grid,)](flat, add_out, n, self.scalar, BLOCK_SIZE=BLOCK)

        # exact sorted unique values and each element's rank into them
        uniq, idx = torch.unique(add_out, sorted=True, return_inverse=True)
        M = uniq.numel()
        M_pow2 = max(triton.next_power_of_2(M), 16)
        _scatter_kernel[(grid,)](uniq, idx, sorted_out, n, M=M_pow2, BLOCK_SIZE=BLOCK)
        return sorted_out
