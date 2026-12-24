import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(
    X, OUT,
    N, C, M, K,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    BC: tl.constexpr,
):
    # Grid: (M // BM, K // BK, N // BN)   [3D, <= 65535]
    # Program owns an (n-tile BN, m-tile BM, k-tile BK) region. It max-reduces
    # over the C channel values (looped in BC steps) and over the BN n-planes,
    # then writes log2(max) into OUT[n, 0, m, k] for each n.
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_n = tl.program_id(2)

    s_n = C * M * K
    s_c = M * K
    s_m = K
    MK = M * K

    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = pid_k * BK + tl.arange(0, BK)

    # X[n, c, m, k] = n*s_n + c*s_c + m*s_m + k  ->  (BC, BN, BM, BK)
    base = (offs_n[None, :, None, None] * s_n
            + offs_m[None, None, :, None] * s_m
            + offs_k[None, None, None, :])
    running_max = tl.full((BN, BM, BK), float("-inf"), dtype=tl.float32)
    for c in tl.range(0, C, BC):
        offs_c = c + tl.arange(0, BC)
        xaddr = base + offs_c[:, None, None, None] * s_c
        x = tl.load(X + xaddr)              # (BC, BN, BM, BK)
        mx = tl.max(x, axis=0)              # (BN, BM, BK)  max over channels
        running_max = tl.maximum(running_max, mx)

    result = tl.math.log2(running_max)      # (BN, BM, BK)

    # OUT[n, 0, m, k] = n*(M*K) + m*K + k  ->  (BN, BM, BK)
    outaddr = (offs_n[:, None, None] * MK
               + offs_m[None, :, None] * K
               + offs_k[None, None, :])
    tl.store(OUT + outaddr, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, M, K = x.shape

        out = torch.empty((N, 1, M, K), dtype=x.dtype, device=x.device)

        # 3D grid kept <= 65535 (coreDim limit); BN merges the n-dim so the grid
        # fits. Tile (BC, BN, BM, BK) small enough to clear the HIR UB cap.
        BM = 8
        BK = 8
        BN = 4
        BC = 8

        grid = (M // BM, K // BK, N // BN)   # 64 * 128 * 16 = 131072
        _max_log2_kernel[grid](
            x, out,
            N, C, M, K,
            BM=BM, BK=BK, BN=BN, BC=BC,
        )
        return out
