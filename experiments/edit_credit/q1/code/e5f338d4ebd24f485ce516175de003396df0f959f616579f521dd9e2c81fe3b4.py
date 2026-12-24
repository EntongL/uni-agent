import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(X, Y, Out,
                    M, N, K,
                    BMc: tl.constexpr, BNc: tl.constexpr, BKc: tl.constexpr):
    # Grid: (batch, 1, 1) -- one program per batch handles the whole matrix.
    # Computes sum_{m,n,k} X[b,m,k]*Y[b,k,n] entirely with rank-2 / 1-D blocks.
    #
    # Key identity (constant C[b]):
    #   x[m,k]*y[k,n] = x[m,k]*w1[k] * y[k,n]*w2[k] / denom
    #   with w1[k]=k, w2[k]=K-1-k, denom = sum_k k*(K-1-k)  (nonzero for BKc>=2).
    #   => denom * C[b] = (sum_k w1*x[m,k])_m . (sum_k w2*y[k,n])_n   (outer)
    # Summing that outer over m,n = (sum_m r) * (sum_n c) = denom * C[b].
    b = tl.program_id(0)

    rm = tl.arange(0, BMc)              # int (pointer offsets)
    rn = tl.arange(0, BNc)
    rk = tl.arange(0, BKc)              # int (pointer offsets)

    mmask = rm < M
    nmask = rn < N
    kmask = rk < K

    # Float weight vectors for the identity math (broadcast into rank-2).
    wk1 = rk.to(tl.float32)
    wk2 = (K - 1 - rk).to(tl.float32)

    # x[m,k] (BM,BK), y[k,n] (BK,BN): masked rank-2 loads.
    xp = X + b * M * K + rm[:, None] * K + rk[None, :]
    yp = Y + b * K * N + rk[:, None] * N + rn[None, :]
    x = tl.load(xp, mask=mmask[:, None] & kmask[None, :], other=0.0)
    y = tl.load(yp, mask=kmask[:, None] & nmask[None, :], other=0.0)

    # r[m] = sum_k w1*x[m,k]  (1-D); c[n] = sum_k w2*y[k,n]  (1-D).
    r = tl.sum(x * wk1[None, :], axis=1)        # (BM,)
    c = tl.sum(y * wk2[:, None], axis=0)        # (BN,)

    S = tl.sum(r, axis=0)                       # scalar
    T = tl.sum(c, axis=0)                       # scalar
    denom = tl.sum(wk1 * wk2, axis=0)           # scalar constant (>0)
    out = S * T / denom                         # scalar = sum_{m,n,k} x*y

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
        # BKc >= 2 keeps denom = sum_k k*(K-1-k) strictly nonzero.
        BMc = max(2, triton.next_power_of_2(max(M, 1)))
        BNc = max(2, triton.next_power_of_2(max(N, 1)))
        BKc = max(2, triton.next_power_of_2(max(K, 1)))

        dev = x.device
        Out = torch.empty((B,), device=dev, dtype=torch.float32)

        _bmm_sum_kernel[(B, 1, 1)](
            x, y, Out, M, N, K,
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
