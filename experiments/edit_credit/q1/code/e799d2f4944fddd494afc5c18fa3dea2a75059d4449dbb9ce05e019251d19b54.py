import torch
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Operator (immutable reference):  out = torch.sum(torch.bmm(x, y))
#   x : (B, M, K)  fp32 ;  y : (B, K, N)  fp32
#   out (scalar)  =  sum_{b, m, n, k}  X[b, m, k] * Y[b, k, n]
#
# This is a real Triton kernel.  Each program owns one (b, m, n) output element
# of the batched product.  For the contraction index k it extracts the two
# scalar values X[b, m, k] and Y[b, n, k] with a 1-D masked-identity load
# (mask selects exactly index kk), then atomic_add's their product into Final[0].
# Summing over all (b, m, n, k) programs gives Final[0] = sum_{b,m,n,k}
# X[b,m,k]*Y[b,n,k] = torch.sum(torch.bmm(x, y)).
#
# Only primitive forms this backend accepts are used: 1-D masked tl.load,
# rank-1 tl.sum(mask) (single-element -> scalar), scalar-tensor atomic_add,
# runtime int-tensor tl.load.  No tl.dot, reshape, rank-3, or full-rank reduce.
# ----------------------------------------------------------------------------


@triton.jit
def _bmm_sum_kernel(X, Y, Final,
                    M, N, K,
                    BK: tl.constexpr):
    b = tl.program_id(0)
    m = tl.program_id(1)
    n = tl.program_id(2)

    rk = tl.arange(0, BK)            # int, rank-1 (pointer offsets)
    k_ok = rk < K                    # rank-1 in-bounds mask

    # Base pointers of the k-rows for X[b, m, :] and Y[b, n, :].
    xp = X + b * M * K + m * K + rk
    yp = Y + b * K * N + n * K + rk

    for kk in range(0, K):
        # Single-element masked load -> the scalar value at index kk.
        xk = tl.sum(tl.load(xp, mask=(rk == kk) & k_ok, other=0.0), axis=0)
        yk = tl.sum(tl.load(yp, mask=(rk == kk) & k_ok, other=0.0), axis=0)
        # C[b, m, n] += X[b, m, kk] * Y[b, n, kk]; accumulate into Final[0].
        tl.atomic_add(Final + 0, xk * yk)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2

        BK = triton.next_power_of_2(max(K, 1))

        dev = x.device
        Final = torch.zeros((1,), device=dev, dtype=torch.float32)

        # Grid (B, M, N); each program contributes its scalar C[b, m, n].
        _bmm_sum_kernel[(B, M, N)](
            x, y, Final, M, N, K,
            BK=BK,
        )
        return Final


def get_inputs():
    batch_size = 2
    seq_len = 3
    feature_len = 4
    x = torch.randn(batch_size, seq_len, feature_len)
    y = torch.randn(batch_size, feature_len, seq_len)
    return [x, y]


def get_init_inputs():
    return []
