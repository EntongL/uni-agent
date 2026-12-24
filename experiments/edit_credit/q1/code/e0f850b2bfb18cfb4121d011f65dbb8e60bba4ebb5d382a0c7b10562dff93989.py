import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reduce_kernel(x1_ptr, x2_ptr, part_ptr, K, NT, T1: tl.constexpr, T2: tl.constexpr):
    s = tl.program_id(0)
    nt = tl.program_id(1)
    base = s * K
    t1o = tl.arange(0, T1)
    t2o = tl.arange(0, T2)
    p = 0.0
    q = 0.0
    r = 0.0
    for t in tl.range(nt * T1, min(nt * T1 + T1, K), T1):
        off = base + t + t2o
        m = off < base + K
        a = tl.load(x1_ptr + off, mask=m, other=0.0).to(tl.float32)
        b = tl.load(x2_ptr + off, mask=m, other=0.0).to(tl.float32)
        p += tl.sum(a * b)
        q += tl.sum(a * a)
        r += tl.sum(b * b)
    op = (nt * T1) + t1o
    tl.store(part_ptr + (s * NT + op) * 3 + 0, p)
    tl.store(part_ptr + (s * NT + op) * 3 + 1, q)
    tl.store(part_ptr + (s * NT + op) * 3 + 2, r)


@triton.jit
def _combine_kernel(part_ptr, out_ptr, NT, eps, T1: tl.constexpr):
    s = tl.program_id(0)
    t1o = tl.arange(0, T1)
    P = 0.0
    Q = 0.0
    R = 0.0
    for j in tl.range(0, NT):
        basep = (s * NT + j) * 3
        P += tl.load(part_ptr + basep + 0)
        Q += tl.load(part_ptr + basep + 1)
        R += tl.load(part_ptr + basep + 2)
    denom = tl.maximum(tl.sqrt(Q) * tl.sqrt(R), eps)
    val = P / denom
    tl.store(out_ptr + s, val.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        eps = 1e-8
        K = 1
        for i in range(self.flatten_start_dim, self.flatten_end_dim + 1):
            K = K * x1.shape[i]
        M = x1.numel() // K
        T2 = 4096
        NT = (K + T2 - 1) // T2
        part = torch.empty((M, NT, 3), device=x1.device, dtype=torch.float32)
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        T1 = triton.next_power_of_2(NT)
        _reduce_kernel[(M, NT)](x1, x2, part, K, NT, T1=T1, T2=T2)
        _combine_kernel[(M,)](part, out, NT, eps, T1=T1)
        return out
