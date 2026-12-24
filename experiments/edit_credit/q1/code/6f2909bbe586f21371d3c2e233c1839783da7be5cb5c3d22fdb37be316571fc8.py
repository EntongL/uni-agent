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
    # Grid: (M // BM, K // BK, N // BN)  -> 3D, <= 65535 (coreDim cap).
    # Program owns (n-tile BN, m-tile BM, k-tile BK). Max over C channels
    # (looped in BC), then log2 -> OUT[n, 0, m, k].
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

    base = (offs_n[None, :, None, None] * s_n
            + offs_m[None, None, :, None] * s_m
            + offs_k[None, None, None, :])  # (BN, BM, BK)

    running_max = tl.full((BN, BM, BK), float("-inf"), dtype=tl.float32)
    for c in tl.range(0, C, BC):
        offs_c = c + tl.arange(0, BC)
        xaddr = base + offs_c[:, None, None, None] * s_c  # (BC, BN, BM, BK)
        x = tl.load(X + xaddr)
        mx = tl.max(x.to(tl.float32), axis=0)  # (BN, BM, BK)
        running_max = tl.maximum(running_max, mx)

    result = tl.math.log2(running_max)  # (BN, BM, BK)

    outaddr = (offs_n[:, None, None] * MK
               + offs_m[None, :, None] * s_m
               + offs_k[None, None, :])
    tl.store(OUT + outaddr, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, M, K = x.shape

        out = torch.empty((N, 1, M, K), dtype=x.dtype, device=x.device)

        # 3D grid kept <= 65535 (coreDim). BN merges the n-dim into the program.
        # BM=BK=16, BN=4, BC=8 -> grid=(512/16, 1024/16, 64/4)=32*64*16=32768.
        # per-iteration load = BC*BN*BM*BK = 8*4*16*16 = 8192 floats (32KB).
        BM = 16
        BK = 16
        BN = 4
        BC = 8

        grid = (M // BM, K // BK, N // BN)   # 32 * 64 * 16 = 32768
        _max_log2_kernel[grid](
            x, out,
            N, C, M, K,
            BM=BM, BK=BK, BN=BN, BC=BC,
        )
        return out
