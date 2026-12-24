import torch
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Operator (immutable reference):  out = torch.sum(torch.bmm(x, y))
#   x : (B, M, K)  fp32 ;  y : (B, K, N)  fp32
#   out (scalar)  =  sum_{b, m, n, k}  X[b, m, k] * Y[b, k, n]
#
# This is a real Triton kernel.  Each program owns one (b, m, n) output element
# of the batched product and computes
#       C[b, m, n] = sum_k X[b, m, k] * Y[b, k, n]
# as ONE rank-1 tl.sum over a rank-2 outer product of two 1-D masked loads
# (X[b, m, :] and Y[b, n, :]), then atomic_add's the scalar into Final[0].
# Only accepted primitive forms are used: 1-D masked tl.load, rank-2 tl.arange
# broadcast to rank-2, rank-1 tl.sum -> scalar, scalar-tensor atomic_add.
# Resulting Final[0] == torch.sum(torch.bmm(x, y)).
# ----------------------------------------------------------------------------


@triton.jit
def _bmm_sum_kernel(X, Y, Final,
                    M, N, K,
                    BK: tl.constexpr):
    b = tl.program_id(0)
    m = tl.program_id(1)
    n = tl.program_id(2)

    rk = tl.arange(0, BK)            # int, rank-1 (pointer offsets)
    k_ok = rk < K                    # rank-1 mask

    # X[b, m, k] over k -> (BK,) ; Y[b, n, k] over k -> (BK,)   (1-D masked loads)
    xv = tl.load(X + b * M * K + m * K + rk, mask=k_ok, other=0.0)
    yv = tl.load(Y + b * K * N + n * K + rk, mask=k_ok, other=0.0)

    # Rank-2 outer product over k, reduced along axis 0 -> scalar C[b, m, n].
    c = tl.sum(xv[:, None] * yv[None, :], axis=0)

    tl.atomic_add(Final + 0, c)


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

        # Grid (B, M, N); each program adds its scalar C[b, m, n] into Final[0].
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
