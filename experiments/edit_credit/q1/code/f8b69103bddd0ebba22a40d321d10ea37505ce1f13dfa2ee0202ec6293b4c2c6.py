import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_partials_kernel(x1_ptr, x2_ptr, dotp_ptr, n1p_ptr, n2p_ptr, K, NT, T2: tl.constexpr):
    s = tl.program_id(0)
    nt = tl.program_id(1)
    base = s * K + nt * T2
    end = base + T2
    off = base + tl.arange(0, T2)
    m = off < end
    a = tl.load(x1_ptr + off, mask=m, other=0.0).to(tl.float32)
    b = tl.load(x2_ptr + off, mask=m, other=0.0).to(tl.float32)
    tl.store(dotp_ptr + s * NT + nt, tl.sum(a * b))
    tl.store(n1p_ptr + s * NT + nt, tl.sum(a * a))
    tl.store(n2p_ptr + s * NT + nt, tl.sum(b * b))


@triton.jit
def _cosine_combine_kernel(dotp_ptr, n1p_ptr, n2p_ptr, out_ptr, NT, eps):
    s = tl.program_id(0)
    dot = 0.0
    n1 = 0.0
    n2 = 0.0
    for j in tl.range(0, NT):
        dot += tl.load(dotp_ptr + s * NT + j)
        n1 += tl.load(n1p_ptr + s * NT + j)
        n2 += tl.load(n2p_ptr + s * NT + j)
    denom = tl.sqrt(n1 * n2)
    denom = tl.where(denom < eps, eps, denom)
    tl.store(out_ptr + s, (dot / denom).to(out_ptr.dtype.element_ty))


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
        dotp = torch.empty((M, NT), device=x1.device, dtype=torch.float32)
        n1p = torch.empty((M, NT), device=x1.device, dtype=torch.float32)
        n2p = torch.empty((M, NT), device=x1.device, dtype=torch.float32)
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        _cosine_partials_kernel[(M, NT)](x1, x2, dotp, n1p, n2p, K, NT, T2=T2)
        _cosine_combine_kernel[(M,)](dotp, n1p, n2p, out, NT, eps)
        return out
