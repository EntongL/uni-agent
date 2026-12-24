import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _flatten_cosine_kernel(
    x1_ptr, x2_ptr, out_ptr,
    N, M, K,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    base = pid_m * K
    off = tl.arange(0, BLOCK_K)
    mask = off < K

    acc_dot = tl.zeros((BLOCK_K,), tl.float64)
    acc_n1 = tl.zeros((BLOCK_K,), tl.float64)
    acc_n2 = tl.zeros((BLOCK_K,), tl.float64)

    for k0 in range(0, K, BLOCK_K):
        cur = k0 + off
        m = cur < K
        x1 = tl.load(x1_ptr + base + cur, mask=m, other=0.0)
        x2 = tl.load(x2_ptr + base + cur, mask=m, other=0.0)
        a = x1.to(tl.float64)
        b = x2.to(tl.float64)
        acc_dot += a * b
        acc_n1 += a * a
        acc_n2 += b * b

    dot = tl.sum(acc_dot)
    n1 = tl.sum(acc_n1)
    n2 = tl.sum(acc_n2)
    norm1 = tl.sqrt(n1)
    norm2 = tl.sqrt(n2)
    sim = (dot / norm1) / norm2
    tl.store(out_ptr + pid_m, sim.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        x1f = self.flatten_ref(x1)
        x2f = self.flatten_ref(x2)
        if x1f.dim() == 1:
            out = x1f.new_empty((1,))
            _flatten_cosine_kernel[(1,)](x1f, x2f, out, 1, 1, x1f.numel(), BLOCK_K=1024)
            return out
        B, K = x1f.shape
        out = x1f.new_empty((B,), dtype=x1f.dtype)
        BLOCK_K = triton.next_power_of_2(max(K, 1))
        _flatten_cosine_kernel[(B,)](x1f, x2f, out, B, K, K, BLOCK_K=BLOCK_K)
        return out

    def flatten_ref(self, x):
        if self.flatten_start_dim == self.flatten_end_dim:
            return x.reshape(1, -1)
        x = x.contiguous()
        return x.view(x.size(0), -1)
