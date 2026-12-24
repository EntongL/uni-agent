import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_sim_kernel(X1, X2, OUT, N, K, eps, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for r in range(pid, N, nprog):
        base1 = X1 + r * K
        base2 = X2 + r * K
        offs = tl.arange(0, BLOCK_SIZE)
        acc_dot = tl.zeros((), dtype=X1.dtype.element_ty)
        acc_n1 = tl.zeros((), dtype=X1.dtype.element_ty)
        acc_n2 = tl.zeros((), dtype=X1.dtype.element_ty)
        for start in range(0, K, BLOCK_SIZE):
            idx = start + offs
            mask = idx < K
            a = tl.load(base1 + idx, mask=mask, other=0.0)
            b = tl.load(base2 + idx, mask=mask, other=0.0)
            acc_dot += tl.sum(a * b)
            acc_n1 += tl.sum(a * a)
            acc_n2 += tl.sum(b * b)
        denom = tl.sqrt(acc_n1) * tl.sqrt(acc_n2)
        denom = tl.where(denom < eps, eps, denom)
        val = acc_dot / denom
        tl.store(OUT + r, val)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        shape = x1.shape
        ndim = len(shape)
        s = self.flatten_start_dim
        e = self.flatten_end_dim
        if s < 0:
            s = s + ndim
        if e < 0:
            e = e + ndim
        front = 1
        for i in range(s):
            front = front * shape[i]
        feat = 1
        for i in range(s, e + 1):
            feat = feat * shape[i]
        N = front
        K = feat
        out = torch.empty((N,), device=x1.device, dtype=x1.dtype)
        # fixed grid of 256 programs; each loops over its row tiles
        _cosine_sim_kernel[(256,)](x1, x2, out, N, K, 1e-8, BLOCK_SIZE=1024)
        return out
