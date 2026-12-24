import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_flat_kernel(x1_ptr, x2_ptr, out_ptr, K, eps, BLOCK_SIZE: tl.constexpr):
    s = tl.program_id(0)
    base = s * K
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    a = tl.load(x1_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(x2_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    dot = tl.sum(a * b)
    na = tl.sqrt(tl.sum(a * a))
    nb = tl.sqrt(tl.sum(b * b))
    denom = tl.maximum(na * nb, eps)
    val = dot / denom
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
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(K)
        if BLOCK_SIZE > 65536:
            BLOCK_SIZE = 65536
        _cosine_flat_kernel[(M,)](x1, x2, out, K, eps, BLOCK_SIZE=BLOCK_SIZE)
        return out
