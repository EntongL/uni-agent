import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(X, Y, Part,
                    M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                    TILE_M: tl.constexpr, TILE_N: tl.constexpr,
                    NT: tl.constexpr, PSTRIDE: tl.constexpr):
    # Grid: (B, TILE_M, TILE_N).
    #
    # bmm_sum = sum_{b,m,n,k} X[b,m,k] * Y[b,k,n]
    #         = sum_{b,m,n} (sum_k X[b,m,k]*Y[b,k,n])
    #
    # Each program owns one (b, m-tile, n-tile) block.  It loads X-block (BM,BK)
    # and Y-block (BK,BN) (both rank-2, masked), computes every in-tile dot product
    # as a per-k rank-2 outer product accumulated into acc (BM,BN), then writes the
    # sum of that whole block into Part[b, t] (rank-2 store, mask<1).  A final
    # elementwise reduction over the P partials (all rank-1) yields the scalar.
    #
    # All tl.arange bounds are constexpr; loads/stores are rank-2 only.

    b = tl.program_id(0)
    tm = tl.program_id(1)
    tn = tl.program_id(2)

    rm = tm * BM + tl.arange(0, BM)
    rn = tn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    m_ok = rm < M
    n_ok = rn < N
    k_ok = rk < K

    x_ok = m_ok[:, None] & k_ok[None, :]
    y_ok = k_ok[:, None] & n_ok[None, :]

    xp = X + b * M * K + rm[:, None] * K + rk[None, :]
    yp = Y + b * K * N + rk[:, None] * N + rn[None, :]
    xb = tl.load(xp, mask=x_ok, other=0.0)   # (BM, BK) rank-2
    yb = tl.load(yp, mask=y_ok, other=0.0)   # (BK, BN) rank-2

    # In-tile per-m,n dot product via rank-2 outer-product accumulation over k.
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in tl.static_range(BK):
        # xb[:, _] -> (BM,); yb[_, :] -> (BN,) ; rank-2 outer (BM,BN).
        acc += xb[:, _] * yb[_, :]

    # Sum this (BM,BN) block of C[b] values.
    bsum = tl.sum(tl.sum(acc, axis=0), axis=0)   # scalar (rank-0)

    # Rank-2 store into Part[b, t] at element 0.
    t = tm * TILE_N + tn
    idx = tl.arange(0, NT)
    tl.store(Part + b * PSTRIDE + t, bsum, mask=idx < 1)


@triton.jit
def _sum_scalar(Part, Final, P,
                PSTRIDE: tl.constexpr, TILE: tl.constexpr):
    # Grid: (P,). Each program sums one Part[b, t] over m-tiles, then atomically
    # adds its scalar contribution to Final[0].
    pt = tl.program_id(0)
    b = pt // TILE
    t = pt % TILE
    idx = tl.arange(0, TILE)
    v = tl.load(Part + b * PSTRIDE + t * TILE + idx, mask=idx < 1)
    tl.atomic_add(Final, tl.sum(v, axis=0))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2

        # Small reference shapes: cover each dim with a single power-of-two tile.
        BM = triton.next_power_of_2(max(M, 1))
        BN = triton.next_power_of_2(max(N, 1))
        BK = triton.next_power_of_2(max(K, 1))
        TILE_M = 1
        TILE_N = 1
        P = B * TILE_M * TILE_N
        PSTRIDE = TILE_M * TILE_N

        dev = x.device
        Part = torch.empty((P, 1), device=dev, dtype=torch.float32)
        Final = torch.zeros((1,), device=dev, dtype=torch.float32)

        _bmm_sum_kernel[(B, TILE_M, TILE_N)](
            x, y, Part, M, N, K,
            BM=BM, BN=BN, BK=BK,
            TILE_M=TILE_M, TILE_N=TILE_N,
            NT=1, PSTRIDE=PSTRIDE,
        )
        _sum_scalar[(P,)](Part, Final, P, PSTRIDE=PSTRIDE, TILE=TILE_M)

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
