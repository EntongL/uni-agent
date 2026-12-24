import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_bucketize_kernel(x_ptr, buckets_ptr, out_ptr, n_elements,
                          bucket_size, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = -tl.load(x_ptr + offs, mask=mask, other=0.0)
    # Replicate torch.bucketize binary search (right=False) over the
    # boundary array exactly as torch does (assumes sorted, but we mirror
    # the same comparisons so results match bit-for-bit).
    lo = tl.zeros([BLOCK], dtype=tl.int32)
    hi = tl.full([BLOCK], bucket_size, dtype=tl.int32)
    while lo < hi:
        mid = (lo + hi) // 2
        mid_val = tl.load(buckets_ptr + mid)
        # torch: if x < boundary[mid]: hi = mid else lo = mid + 1
        go_left = x < mid_val
        hi = tl.where(go_left, mid, hi)
        lo = tl.where(go_left, lo, mid + 1)
    tl.store(out_ptr + offs, lo, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bucket_size):
        super().__init__()
        self.buckets = nn.Parameter(torch.randn(bucket_size))
        self.bucket_size = bucket_size

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _neg_bucketize_kernel[grid](
            x, self.buckets, out, n_elements, self.bucket_size,
            BLOCK=BLOCK,
        )
        return out
