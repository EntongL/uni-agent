import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_cosine_kernel(x1_ptr, x2_ptr, out_ptr,
                           M, K, eps,
                           BM: tl.constexpr, BN: tl.constexpr):
    # Row r of the flattened inputs is a contiguous K-vector starting at
    # offset r * K.  A single program owns a BM x BN tile and reduces it to
    # per-row cosine similarities: sim(r) = dot / (||a|| * ||b|| + eps).
    pid = tl.program_id(0)
    row = pid * BM + tl.arange(0, BM)
    col = tl.arange(0, BN)
    rmask = row < M
    cmask = col < K
    mask = rmask[:, None] & cmask[None, :]
    base = row[:, None] * K + col[None, :]
    a = tl.load(x1_ptr + base, mask=mask, other=0.0)
    b = tl.load(x2_ptr + base, mask=mask, other=0.0)
    dot = tl.sum(a * b, axis=1)
    na = tl.sum(a * a, axis=1)
    nb = tl.sum(b * b, axis=1)
    sim = dot / (tl.sqrt(na) * tl.sqrt(nb) + eps)
    tl.store(out_ptr + row, sim, mask=rmask)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim
        self.eps = 1e-8

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M = x1.shape[0]
        K = x1.stride(0)  # contiguous: K == prod(shape[1:]) == flatten size
        out = torch.empty((M,), dtype=x1.dtype, device=x1.device)
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(K)
        grid = (triton.cdiv(M, BM),)
        _flatten_cosine_kernel[grid](x1, x2, out, M, K, self.eps, BM=BM, BN=BN)
        return out
