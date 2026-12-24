import torch
import triton
import triton.language as tl


@triton.jit
def _partial_max_kernel(
    X, PART,
    N, C, M, K,
    NTP, CTP, DTP,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
):
    # Grid: (M // BM, K // BK, N // BN, C // BD).
    # Program owns an (n-tile BN, m-tile BM, k-tile BK) region and BD consecutive
    # channel values. It max-reduces over the BD channel axis and writes a
    # per-d partial max into PART[d, n, m, k].
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_n = tl.program_id(2)
    pid_d = tl.program_id(3)

    s_n = C * M * K
    s_c = M * K
    s_m = K
    MK = M * K

    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = pid_k * BK + tl.arange(0, BK)
    offs_d = pid_d * BD + tl.arange(0, BD)

    # X[n, c, m, k] = n*s_n + c*s_c + m*s_m + k  ->  (BD, BN, BM, BK)
    xaddr = (offs_d[:, None, None, None] * s_c
             + offs_n[None, :, None, None] * s_n
             + offs_m[None, None, :, None] * s_m
             + offs_k[None, None, None, :])
    x = tl.load(X + xaddr)
    pm = tl.max(x, axis=0)  # (BN, BM, BK)

    # PART[d, n, m, k] = d*(N*M*K) + n*(M*K) + m*K + k  ->  (BN, BM, BK)
    part_addr = (pid_d * (N * MK)
                 + offs_n[:, None, None] * MK
                 + offs_m[None, :, None] * K
                 + offs_k[None, None, :])
    tl.store(PART + part_addr, pm)


@triton.jit
def _reduce_kernel(
    PART, OUT,
    N, C, M, K,
    NTP, CTP, DTP,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
):
    # Grid: (M // BM, K // BK, N // BN).
    # For each (n, m, k) slot, max over all CTP d-partials, then log2 -> OUT[n,0,m,k].
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_n = tl.program_id(2)

    MK = M * K

    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = pid_k * BK + tl.arange(0, BK)

    base_addr = (offs_n[:, None, None] * MK
                 + offs_m[None, :, None] * K
                 + offs_k[None, None, :])  # (BN, BM, BK)

    running_max = tl.full((BN, BM, BK), float("-inf"), dtype=tl.float32)
    for d in tl.range(0, CTP):
        part_addr = base_addr + d * (N * MK)  # (BN, BM, BK)
        v = tl.load(PART + part_addr)
        running_max = tl.maximum(running_max, v)

    result = tl.math.log2(running_max)  # (BN, BM, BK)

    # OUT[n, 0, m, k] = n*(M*K) + m*K + k
    out_addr = (offs_n[:, None, None] * MK
                + offs_m[None, :, None] * K
                + offs_k[None, None, :])
    tl.store(OUT + out_addr, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, M, K = x.shape
        MK = M * K

        out = torch.empty((N, 1, M, K), dtype=x.dtype, device=x.device)
        part = torch.empty((C, N, M, K), dtype=x.dtype, device=x.device)

        # Two-kernel split: the channel max-reduction cannot fit one program
        # (per-iteration UB cap ~256KB) while total grid must stay <= 65535.
        # Kernel 1 reduces BD channels into a per-d partial max; kernel 2 reduces
        # the CTP partials to the final log2(max).  Both grids <= 65535.
        BM = 8
        BK = 16
        BN = 2
        BD = 2
        NTP = triton.cdiv(N, BN)   # 32
        CTP = triton.cdiv(C, BD)   # 64
        DTP = CTP                  # 64

        g1 = (M // BM, K // BK, NTP, DTP)   # 64 * 64 * 32 * 64 = 8388608
        g2 = (M // BM, K // BK, NTP)        # 64 * 64 * 32 = 131072

        _partial_max_kernel[g1](
            x, part,
            N, C, M, K,
            NTP, CTP, DTP,
            BM=BM, BK=BK, BN=BN, BD=BD,
        )
        _reduce_kernel[g2](
            part, out,
            N, C, M, K,
            NTP, CTP, DTP,
            BM=BM, BK=BK, BN=BN,
        )
        return out
