import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_kernel(x1, x2, out,
                              batch_size, feat_dim,
                              NUM_PROGS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    pid0 = tl.program_id(0)
    for r in range(pid0, batch_size, NUM_PROGS):
        a_base = x1 + r * feat_dim
        b_base = x2 + r * feat_dim

        a2 = tl.zeros((), dtype=x1.dtype.element_ty)
        b2 = tl.zeros((), dtype=x1.dtype.element_ty)
        dot = tl.zeros((), dtype=x1.dtype.element_ty)

        for base in range(0, feat_dim, BLOCK_SIZE):
            mask = (base + offs) < feat_dim
            a = tl.load(a_base + base + offs, mask=mask, other=0.0)
            b = tl.load(b_base + base + offs, mask=mask, other=0.0)
            a2 += tl.sum(a * a)
            b2 += tl.sum(b * b)
            dot += tl.sum(a * b)

        denom = tl.sqrt(a2) * tl.sqrt(b2)
        val = tl.where(denom > 0.0, dot / denom, 0.0)
        tl.store(out + r, val)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        s = x1.shape
        ndim = len(s)
        start = self.flatten_start_dim
        end = self.flatten_end_dim
        if start < 0:
            start += ndim
        if end < 0:
            end += ndim
        if start < 0:
            start = 0
        if start > ndim:
            start = ndim
        if end < start:
            end = start
        if end > ndim - 1:
            end = ndim - 1

        pre = 1
        for i in range(start):
            pre *= s[i]
        mid = 1
        for i in range(start, end + 1):
            mid *= s[i]
        post = 1
        for i in range(end + 1, ndim):
            post *= s[i]

        # Flatten dims [start..end] into a single feature axis; leading dims
        # (before start) become the batch axis for cosine similarity.
        x1f = x1.reshape(pre, mid, post).reshape(pre * post, mid)
        x2f = x2.reshape(pre, mid, post).reshape(pre * post, mid)
        x1f = x1f.contiguous()
        x2f = x2f.contiguous()

        batch_size = pre * post
        feat_dim = mid
        out = torch.empty((batch_size,), device=x1.device, dtype=x1.dtype)
        grid = (256,)
        _cosine_similarity_kernel[grid](x1f, x2f, out, batch_size, feat_dim,
                                        NUM_PROGS=256, BLOCK_SIZE=1024)
        return out.reshape(pre)
