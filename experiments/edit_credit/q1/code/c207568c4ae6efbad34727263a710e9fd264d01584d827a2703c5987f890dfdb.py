import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_flat_kernel(x1_ptr, x2_ptr, out_ptr, K, eps, T2: tl.constexpr):
    s = tl.program_id(0)
    base = s * K
    off = tl.arange(0, T2)
    m = off < K
    a = tl.load(x1_ptr + base + off, mask=m, other=0.0).to(tl.float32)
    b = tl.load(x2_ptr + base + off, mask=m, other=0.0).to(tl.float32)
    dot = tl.sum(a * b)
    n1 = tl.sum(a * a)
    n2 = tl.sum(b * b)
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
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        T2 = triton.next_power_of_2(K)
        _cosine_flat_kernel[(M,)](x1, x2, out, K, eps, T2=T2)
        return out
