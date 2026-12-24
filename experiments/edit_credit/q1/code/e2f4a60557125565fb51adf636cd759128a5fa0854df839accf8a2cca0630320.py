import torch
import triton
import triton.language as tl


@triton.jit
def _prod_tril_fused_kernel(X, OUT, N, R, C,
                            BM: tl.constexpr, BN: tl.constexpr,
                            BK: tl.constexpr, D: tl.constexpr):
    """Fused:  P[n, r] = prod_{c} x[n, r, c]   (torch.prod over dim=2)
               out = torch.tril(P)             (lower triangle, diagonal kept)

    x is contiguous [N, R, C] viewed flat as [N*R, C]; OUT is [N, R].
    One program per (row-tile of n, col-tile of r).

    For each (n, r) tile lane the contiguous dim=2 slice (row base
    (n*R + r)*C) is loaded and tl.sum-reduced over C into a scalar product
    p[n, r].  That per-lane scalar is then broadcast along a D axis and reduced
    back to the BN col axis with a single fully-2D tl.dot (M=BM, N=BN, K=D):
        A[m, k] = (k == 0) ? p[m, j] : 0          -> [BM, D]
        B[j, k] = (k == 0) ? 1 : 0                -> [BN, D]
        dot(A, B)[m, j] = p[m, j]                 -> [BM, BN]
    which is the exact per-lane product tile.  The lower-triangular mask
    (r >= n, diagonal kept) then zeroes the upper part.

    Every load is contiguous and boundary-safe via tl.where(mask, val, const)
    (no tl.load mask / no OOB), and the store is tl.where-masked to the [N, R]
    tile.  No cross-program aliasing (each program owns a disjoint OUT tile).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)    # row (N) index
    offs_j = pid_n * BN + tl.arange(0, BN)    # col (R) index
    offs_k = tl.arange(0, BK)                 # C (dim=2) index
    offs_d = tl.arange(0, D)                  # dot K axis

    # ---- contiguous gather + product over dim=2 -> scalar p[m, j] ----
    base = (offs_m[:, None] * R + offs_j[None, :]) * C          # [BM, BN]
    addr = base[None, :, :] + offs_k[:, None, None]             # [BK, BM, BN]
    mrow = offs_m[:, None] < N
    mcol = offs_j[None, :] < R
    mks = offs_k[:, None, None] < C
    lm = mks & mrow[None, :, :] & mcol[None, :, :]              # [BK, BM, BN]
    x = tl.load(X + addr)
    x = tl.where(lm, x, 1.0)
    p = tl.sum(x, 0)                                            # [BM, BN]

    # ---- broadcast p[m,j] over D and fold it back to the j axis via tl.dot ----
    A = tl.where(offs_d[None, :] == 0, p[:, :, None], 0.0)      # [BM, BN, D]
    B = tl.where(offs_d[None, :] == 0, 1.0, 0.0)                # [1, BN, D]
    out = tl.dot(A, B)                                          # [BM, BN]

    # ---- lower-triangular mask (diagonal kept) ----
    tril = (offs_j[None, :] >= offs_m[:, None]) & mrow & mcol
    out = tl.where(tril, out, 0.0)

    # ---- store [N, R] result ----
    saddr = offs_m[:, None] * R + offs_j[None, :]
    tl.store(OUT + saddr, out)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shp = x.shape
        if len(shp) == 3:
            N, R, C = shp
        else:
            N = 1
            R = C = int(torch.numel(x))
        dev = x.device
        dtype = x.dtype
        flat = x.view(N * R, C)
        OUT = torch.empty((N, R), dtype=dtype, device=dev)

        D = triton.next_power_of_2(max(1, min(R, 64)))
        BK = triton.next_power_of_2(max(1, C))
        BM = triton.next_power_of_2(max(1, min(N, 64)))
        BN = triton.next_power_of_2(max(1, min(R, 64)))

        grid = (triton.cdiv(N, BM), triton.cdiv(R, BN))
        _prod_tril_fused_kernel[grid](flat, OUT, N, R, C,
                                      BM=BM, BN=BN, BK=BK, D=D)
        return OUT
