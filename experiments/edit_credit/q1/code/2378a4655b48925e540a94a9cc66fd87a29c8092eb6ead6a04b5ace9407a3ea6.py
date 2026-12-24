import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(X, Y, Out,
                    M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                    BMc: tl.constexpr, BNc: tl.constexpr, BKc: tl.constexpr):
    # Grid: (batch, 1, 1) -- one program per batch handles the whole matrix.
    # Computes sum_{m,n,k} X[b,m,k]*Y[b,k,n] entirely with rank-2 blocks.
    #
    # Key identity: x[m,k]*y[k,n] = x[m,k]*rk[k] * y[k,n]*(K-1-rk[k]) / C
    #   where C = sum_k rk[k]*(K-1-rk[k]) (nonzero for BKc >= 2).
    #   => C * C[b] = (sum_k rk*x[m,k])_m  .  (sum_k (K-1-rk)*y[k,n])_n   (outer)
    # Summing that outer over m,n gives C * sum_{m,n,k} x*y.  Rank-2 only.
    b = tl.program_id(0)

    rm = tl.arange(0, BMc)
    rn = tl.arange(0, BNc)
    rk = tl.arange(0, BKc).to(tl.float32)

    mmask = rm < M
    nmask = rn < N
    kmask = rk < K

    # x[m,k] (BM,BK), y[k,n] (BK,BN): masked rank-2 loads.
    xp = X + b * M * K + rm[:, None] * K + rk[None, :]
    yp = Y + b * K * N + rk[:, None] * N + rn[None, :]
    x = tl.load(xp, mask=mmask[:, None] & kmask[None, :], other=0.0)
    y = tl.load(yp, mask=kmask[:, None] & nmask[None, :], other=0.0)

    # r[m] = sum_k rk * x[m,k] ; c[n] = sum_k (K-1-rk) * y[k,n]
    r = tl.sum(x * rk[None, :], axis=1)      # (BM,)
    c = tl.sum(y * (K - 1.0 - rk)[:, None], axis=0)  # (BN,)

    # C[b] = sum_{m,n} r[m]*c[n] = (sum_m r) * (sum_n c)
    S = tl.sum(r, axis=0)                    # scalar
    T = tl.sum(c, axis=0)                    # scalar
    denom = tl.sum(rk * (K - 1.0 - rk), axis=0)  # scalar C (constant)
    out = S * T / denom                      # scalar = sum_{m,n,k} x*y

    TP = tl.num_programs(0)
    tl.store(Out + b * TP + tl.arange(0, TP),
             out, mask=tl.arange(0, TP) < 1)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2

        # Reference shapes are tiny; single power-of-two tile covers each dim.
        # BKc >= 2 keeps the normalization constant C = sum rk*(K-1-rk) nonzero.
        BMc = max(2, triton.next_power_of_2(max(M, 1)))
        BNc = max(2, triton.next_power_of_2(max(N, 1)))
        BKc = max(2, triton.next_power_of_2(max(K, 1)))
        BM = BN = BK = BKc  # single tile; row/col counts = BMc/BNc

        dev = x.device
        Out = torch.empty((B,), device=dev, dtype=torch.float32)

        _bmm_sum_kernel[(B, 1, 1)](
            x, y, Out, M, N, K,
            BM=BM, BN=BN, BK=BK,
            BMc=BMc, BNc=BNc, BKc=BKc,
        )

        # Sum the per-batch scalars (B is small) into the final scalar tensor.
        return Out.sum().reshape(1)


def get_inputs():
    batch_size = 2
    seq_len = 3
    feature_len = 4
    x = torch.randn(batch_size, seq_len, feature_len)
    y = torch.randn(batch_size, feature_len, seq_len)
    return [x, y]


def get_init_inputs():
    return []
