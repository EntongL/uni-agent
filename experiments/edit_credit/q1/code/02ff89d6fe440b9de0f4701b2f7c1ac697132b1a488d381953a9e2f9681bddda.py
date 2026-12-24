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
        s1 = x1.shape
        x1 = self._flatten(x1)
        x2 = self._flatten(x2)
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        batch_size = x1.numel() // x1.shape[-1]
        feat_dim = x1.shape[-1]
        out = torch.empty((batch_size,), device=x1.device, dtype=x1.dtype)
        grid = (256,)
        _cosine_similarity_kernel[grid](x1, x2, out, batch_size, feat_dim,
                                        NUM_PROGS=256, BLOCK_SIZE=1024)
        return out.reshape(self._leading_shape(x1, s1))

    def _leading_shape(self, x, s):
        start = self.flatten_start_dim
        if start < 0:
            start += len(s)
        start = max(0, min(start, len(s)))
        lead = 1
        for i in range(start):
            lead *= s[i]
        return (lead,)

    def _flatten(self, x):
        s = x.shape
        start = self.flatten_start_dim
        end = self.flatten_end_dim
        if start < 0:
            start += len(s)
        if end < 0:
            end += len(s)
        start = max(0, min(start, len(s)))
        end = max(start, min(end, len(s) - 1))
        if end < start:
            end = start
        pre = 1
        for i in range(start):
            pre *= s[i]
        post = 1
        for i in range(end + 1, len(s)):
            post *= s[i]
        mid = 1
        for i in range(start, end + 1):
            mid *= s[i]
        return x.reshape(pre, mid, post).reshape(pre * post, mid)
