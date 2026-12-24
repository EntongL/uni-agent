import torch
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Operator (immutable reference):  out = torch.sum(torch.bmm(x, y))
#   x : (B, M, K)  fp32 ;  y : (B, K, N)  fp32 ;  out : scalar
#   out = sum_{b,m,n,k}  X[b,m,k] * Y[b,k,n]
#
# Backend note: on this NPU backend tl.dot / 2-D tile tl.sum is numerically
# unreliable (reproduced a large non-deterministic bias), while per-element
# fp32 products + masked 1-D tl.sum + scalar tl.atomic_add are exact and
# reproducible.  So each program computes its own per-(b,m,n) dot and
# atomically adds it into a per-batch slot F2[b]; a second kernel sums F2[b].
#
# K1: grid (B, M, N).  Program (b,m,n) loads the two k-rows X[b,m,:] and
#     Y[b,:,n] as masked 1-D blocks (other=0.0), forms the elementwise product
#     p = X*Y, computes the per-program scalar dot s = sum_k p (masked 1-D sum,
#     exact fp32, reproducible), and atomic_add's s into F2[b].
#     => F2[b] = sum_{m,n} sum_k X[b,m,k]*Y[b,k,n]
# K2: grid (1,).  Final[0] = sum_b F2[b]  =  sum_{b,m,n,k} X[b,m,k]*Y[b,k,n]
#     == torch.sum(torch.bmm(x, y)).
#
# Uses only: masked 1-D tl.load, scalar/tensor binary ops, tl.sum over a 1-D
# vector, scalar tl.atomic_add on a tensor base.  No tl.dot, no reshape, and no
# max()/min() builtin (block sizes come from Python-side bit_length).
# ----------------------------------------------------------------------------


@triton.jit
def _bmm_partial_kernel(X, Y, F2,
                        M, N, K,
                        BK: tl.constexpr):
    # Grid: (B, M, N)
    b = tl.program_id(0)
    m = tl.program_id(1)
    n = tl.program_id(2)

    rk = tl.arange(0, BK)                 # int, rank-1 offsets
    k_ok = rk < K                         # rank-1 in-bounds mask

    # X[b, m, :] -> (BK,) ; Y[b, :, n] -> (BK,)   (masked 1-D loads)
    xv = tl.load(X + b * M * K + m * K + rk, mask=k_ok, other=0.0)
    yv = tl.load(Y + b * K * N + n * K + rk, mask=k_ok, other=0.0)

    prod = xv * yv                        # (BK,)  X[b,m,k] * Y[b,k,n]
    s = tl.sum(prod, axis=0)              # scalar dot for this (b,m,n)

    # Accumulate the per-program scalar into F2[b] (one fp32 slot per batch).
    tl.atomic_add(F2 + b, s)


@triton.jit
def _bmm_finish_kernel(F2, Final, B,
                       BM: tl.constexpr):
    # Grid: (1,).  Final[0] = sum_b F2[b]
    rb = tl.arange(0, BM)
    b_ok = rb < B
    vals = tl.load(F2 + rb, mask=b_ok, other=0.0)   # (BM,)
    s = tl.sum(vals, axis=0)                        # scalar
    tl.atomic_add(Final + 0, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2

        BK = 1 << ((K - 1).bit_length())            # next power of two >= K
        BM = 1 << ((B - 1).bit_length())            # next power of two >= B
        dev = x.device

        F2 = torch.zeros((B,), device=dev, dtype=torch.float32)
        Final = torch.zeros((1,), device=dev, dtype=torch.float32)

        _bmm_partial_kernel[(B, M, N)](x, y, F2, M, N, K, BK=BK)
        _bmm_finish_kernel[(1,)](F2, Final, B, BM=BM)

        # Scalar 0-dim fp32, matching torch.sum(torch.bmm(x, y)).
        return Final[0]


def get_inputs():
    batch_size = 2
    seq_len = 3
    feature_len = 4
    x = torch.randn(batch_size, seq_len, feature_len)
    y = torch.randn(batch_size, feature_len, seq_len)
    return [x, y]


def get_init_inputs():
    return []
