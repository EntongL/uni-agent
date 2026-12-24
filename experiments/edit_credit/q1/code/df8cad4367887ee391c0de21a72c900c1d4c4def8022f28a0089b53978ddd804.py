import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, scalar, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0) + scalar
    # global sort (ascending) of the added values
    vals = tl.sort(vals, dim=0)
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        n = x.numel()
        x_flat = x.reshape(-1)
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = triton.next_power_of_2(max(1, n))
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _add_sort_kernel[grid](x_flat, out, self.scalar, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
