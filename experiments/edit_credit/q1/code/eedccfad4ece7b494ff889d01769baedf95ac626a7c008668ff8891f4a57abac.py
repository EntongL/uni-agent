import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_cosine_kernel(x1_ptr, x2_ptr, out_ptr, k, eps, N: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    for pid in tl.static_range(0, N):
        row1 = x1_ptr + pid * k
        row2 = x2_ptr + pid * k
        offs = tl.arange(0, BLOCK_SIZE)
        dot_acc = tl.zeros((), dtype=x1_ptr.dtype.element_ty)
        n1_acc = tl.zeros((), dtype=x1_ptr.dtype.element_ty)
        n2_acc = tl.zeros((), dtype=x1_ptr.dtype.element_ty)
        for k0 in range(0, k, BLOCK_SIZE):
            kidx = k0 + offs
            kmask = kidx < k
            a = tl.load(row1 + kidx, mask=kmask, other=0.0)
            b = tl.load(row2 + kidx, mask=kmask, other=0.0)
            dot_acc += tl.sum(a * b)
            n1_acc += tl.sum(a * a)
            n2_acc += tl.sum(b * b)
        denom = tl.sqrt(n1_acc) * tl.sqrt(n2_acc)
        denom = tl.where(denom < eps, eps, denom)
        tl.store(out_ptr + pid, dot_acc / denom)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        ndim = x1.dim()
        s = self.flatten_start_dim
        e = self.flatten_end_dim
        if s < 0:
            s = s + ndim
        if e < 0:
            e = e + ndim
        front = 1
        for i in range(s):
            front = front * x1.shape[i]
        feat = 1
        for i in range(s, e + 1):
            feat = feat * x1.shape[i]
        n = front
        k = feat
        out = torch.empty(n, device=x1.device, dtype=x1.dtype)
        _flatten_cosine_kernel[(1,)](x1, x2, out, k, 1e-8, N=n, BLOCK_SIZE=1024)
        return out
