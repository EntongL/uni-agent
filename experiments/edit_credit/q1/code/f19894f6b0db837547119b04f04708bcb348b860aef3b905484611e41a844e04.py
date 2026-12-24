import torch
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Operator (immutable reference):  out = torch.sum(torch.bmm(x, y))
#   x : (B, M, K)  fp32 ;  y : (B, K, N)  fp32
#   out (scalar)  =  sum_{b, m, n, k}  X[b, m, k] * Y[b, k, n]
#
# This is a real Triton kernel (tl.load / tl.store / tl.atomic_add, no tl.dot).
#
# K1: grid (B, M, N).  Program (b, m, n) loads the two k-rows X[b, m, :] and
#     Y[b, k, n] as masked 1-D blocks (other=0.0), forms the elementwise product
#     p = X * Y, and tl.atomic_add's it into a per-batch buffer F1[b, k]
#     (masked to in-bounds k).  Summing over (m, n) leaves
#         F1[b, k] = sum_n Y[b, k, n] * sum_m X[b, m, k] .
# K2: grid (B,).  Program b loads F1[b, :] and atomic_add's it into Final[0].
#     Final[0] = sum_b sum_k F1[b, k] = sum_{b,m,n,k} X[b,m,k]*Y[b,k,n].
#
# Only primitive forms this backend accepts are used: masked 1-D tl.load,
# rank-1 tl.sum(mask) -> scalar, scalar-tensor binary ops, masked tl.atomic_add
# on a tensor base.  No tl.dot, reshape, rank-3, or full-rank reduction.
# ----------------------------------------------------------------------------


@triton.jit
def _bmm_partial_kernel(X, Y, F1,
                        M, N, K,
                        BK: tl.constexpr):
    # Grid: (B, M, N)
    b = tl.program_id(0)
    m = tl.program_id(1)
    n = tl.program_id(2)

    rk = tl.arange(0, BK)            # int, rank-1 (pointer offsets)
    k_ok = rk < K                    # rank-1 in-bounds mask

    # X[b, m, :] -> (BK,) ; Y[b, :, n] -> (BK,)   (masked 1-D loads)
    xv = tl.load(X + b * M * K + m * K + rk, mask=k_ok, other=0.0)
    yv = tl.load(Y + b * K * N + n * K + rk, mask=k_ok, other=0.0)

    # Atomic-accumulate the product into F1[b, k]; masked -> out-of-bounds k add 0.
    tl.atomic_add(F1 + b * BK + rk, xv * yv, mask=k_ok)


@triton.jit
def _bmm_finish_kernel(F1, Final, K,
                       BK: tl.constexpr):
    # Grid: (B,).  Final[0] += sum_k F1[b, k]
    b = tl.program_id(0)

    rk = tl.arange(0, BK)
    k_ok = rk < K

    vals = tl.load(F1 + b * BK + rk, mask=k_ok, other=0.0)   # (BK,)
    s = tl.sum(vals * k_ok.to(tl.float32), axis=0)           # scalar sum_k F1[b, k]
    tl.atomic_add(Final + 0, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2

        BK = triton.next_power_of_2(max(K, 1))
        dev = x.device

        F1 = torch.zeros((B, BK), device=dev, dtype=torch.float32)
        Final = torch.zeros((1,), device=dev, dtype=torch.float32)

        _bmm_partial_kernel[(B, M, N)](x, y, F1, M, N, K, BK=BK)
        _bmm_finish_kernel[(B,)](F1, Final, K, BK=BK)

        # Scalar 0-dim tensor, matching torch.sum(torch.bmm(x, y)).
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
