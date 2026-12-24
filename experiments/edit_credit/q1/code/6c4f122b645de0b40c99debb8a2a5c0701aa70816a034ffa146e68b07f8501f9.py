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
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x = -x
    # bucketize: number of buckets strictly less than x
    bidx = tl.arange(0, 32)
    bmask = bidx < bucket_size
    buckets = tl.load(buckets_ptr + bidx, mask=bmask, other=float('inf'))
    result = tl.sum((buckets[None, :] < x[:, None]).to(tl.int32), axis=1)
    tl.store(out_ptr + offs, result, mask=mask)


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
