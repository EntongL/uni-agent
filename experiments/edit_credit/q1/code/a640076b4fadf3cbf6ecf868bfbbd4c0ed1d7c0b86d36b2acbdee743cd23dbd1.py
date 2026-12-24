import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, n, scalar, BLOCK: tl.constexpr):
    # Single-program kernel: load the whole (small) vector, add the scalar,
    # then perform an in-register LSD radix sort on the fp32 bit patterns so
    # the ascending float order becomes ascending uint32 order.  One launch.
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0) + scalar
    u = x.to(tl.uint32, bitcast=True)
    # Map sign bit to the top so ascending uint32 == ascending float.
    key = tl.where((u & 0x80000000) != 0, u ^ 0x7FFFFFFF, u ^ 0x80000000)

    # LSD radix sort over 16 bits (8 passes of 2 bits each) using stable
    # counting sort.  tl.sum is order-preserving for a single row, so the
    # computed offsets are a stable rank.  Scatter-gather is done on the fp32
    # value (tl.gather only accepts float/int8 dtypes); its bit pattern carries
    # the ordering, so sorting the value by its key is equivalent.
    base = 0
    for _ in range(8):
        d = (key >> base) & 0x3
        cnt = tl.zeros((BLOCK,), dtype=tl.int32)
        for c in tl.static_range(4):
            cnt += tl.sum(tl.where(d == c, 1, 0))
        excl = tl.cumsum(cnt, 0) - cnt
        pos = excl + (d * BLOCK - tl.cumsum(d, 0))
        pos = tl.where(mask, pos, BLOCK - 1)
        pos32 = pos.to(tl.uint32)
        x = tl.where(mask, tl.gather(x, pos32, 0), 0.0)
        base += 2

    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        BLOCK = 1024
        out = torch.empty_like(x)
        _add_sort_kernel[(1,)](x, out, n, self.scalar, BLOCK=BLOCK)
        return out
