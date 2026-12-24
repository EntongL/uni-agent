import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator: out[b, m, n] = exp( sum_k x1[b, m, k] * x2[b, k, n] )
# Shapes are fixed by the episode reference:
#   x1: (B, 5, 10)   x2: (B, 10, 3)   out: (B, 5, 3)
# These dimensions are tiny (all <= 10), so a single program per batch element
# computes the whole 5x3 result using explicit pointer arithmetic.  No tl.dot is
# used because M=5 and N=3 are not multiples of 16.

B = 16
M = 5
K = 10
N = 3


@triton.jit
def _bmm_exp_kernel(x1_ptr, x2_ptr, out_ptr):
    pid = tl.program_id(0)          # one program per batch element
    m = tl.arange(0, M)
    k = tl.arange(0, K)
    n = tl.arange(0, N)

    # per-element strides (contiguous tensors: x1 (B,M,K), x2 (B,K,N), out (B,M,N))
    mS = M * K
    kS = K
    kS2 = K * N
    nS2 = N

    # x1[b, m, k] for all m,k  -> (M, K)
    x1 = tl.load(x1_ptr + pid * mS + m[:, None] * K + k[None, :])
    # x2[b, k, n] for all k,n  -> (K, N)
    x2 = tl.load(x2_ptr + pid * kS2 + k[:, None] * N + n[None, :])

    # C[m, n] = sum_k x1[m, k] * x2[k, n]
    C = tl.sum(x1[:, :, None] * x2[None, :, :], axis=1)   # (M, N)
    C = tl.exp(C)

    out = out_ptr + pid * mS + m[:, None] * N + n[None, :]
    tl.store(out, C)


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B = x1.shape[0]
        M = x1.shape[1]
        K = x1.shape[2]
        N = x2.shape[2]
        out = torch.empty((B, M, N), dtype=x1.dtype, device=x1.device)
        _bmm_exp_kernel[(B,)](x1, x2, out)
        return out
