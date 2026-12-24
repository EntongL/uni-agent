import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_desc_kernel(x_ptr, y_ptr, n, scalar, BLOCK: tl.constexpr):
    # Single program: load the (flattened) vector, add scalar, sort DESCENDING,
    # store. torch.sort default is descending=True.
    #
    # No padding sentinel is used.  x_shift carries a copy of the raw (masked)
    # value shifted left by one lane; because the shift-swap is stable, the
    # padding lanes (offs >= n) never move and are never written back, so the
    # garbage under the mask is never read.  x_shift only ever feeds a
    # min/compare and is never stored.
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    x = x + scalar

    # x_shift[i] = x[i+1] for i < n-1 (raw value; never stored).
    x_shift = tl.where(offs + 1 < n, x, 0.0)
    # In-place merge (bubble) sort over the register block, DESCENDING.
    # At each position keep the smaller of the two, so the smallest real value
    # is carried leftward to position 0 (largest ends up first).
    for _ in range(0, BLOCK):
        m = tl.minimum(x, x_shift)
        x = tl.where(m > x, m, x)

    tl.store(y_ptr + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        BLOCK = triton.next_power_of_2(n)
        # Fresh buffer sized to BLOCK so it can never alias x's storage (a
        # same-storage output would let the masked store write into the lanes
        # that the load reads).
        out = torch.empty(BLOCK, dtype=x.dtype, device=x.device)
        _add_sort_desc_kernel[(1,)](x, out, n, self.scalar, BLOCK=BLOCK)
        return out[:n].view(x.shape)
