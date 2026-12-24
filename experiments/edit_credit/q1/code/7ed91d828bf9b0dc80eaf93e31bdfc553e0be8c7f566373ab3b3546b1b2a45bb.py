import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(
    x_ptr,
    out_ptr,
    n,
    scalar,
    BLOCK: tl.constexpr,
):
    """Add `scalar` to the flattened input, then store the ascending sort.

    Runs in a single program so the whole vector fits in one register tile and
    tl.sort produces the globally sorted result, matching the reference
    torch.add(x, scalar) followed by torch.sort(x) (full-tensor ascending).
    """
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    vals = tl.load(x_ptr + offs, mask=mask, other=float("inf"))
    vals = vals + scalar
    vals = tl.sort(vals)
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        # Single power-of-two block that covers the whole flattened tensor.
        BLOCK = max(triton.next_power_of_2(n), 16)
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        _add_sort_kernel[(1,)](x, out, n, self.scalar, BLOCK=BLOCK)
        return out
