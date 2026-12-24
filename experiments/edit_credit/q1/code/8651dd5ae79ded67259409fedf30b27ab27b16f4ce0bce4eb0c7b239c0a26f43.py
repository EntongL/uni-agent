import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(
    X, OUT,
    N, C, M, K,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Grid: (M // BLOCK_M, K // BLOCK_K, N)
    # One program owns a (BLOCK_M, BLOCK_K) tile of the (m, k) plane for one n.
    # It reduces the max over the 128 channel values (looped in BLOCK_C steps)
    # then writes log2(max) into OUT[n, 0, m, k].
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    n = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    s_n = C * M * K
    s_c = M * K
    s_m = K

    base = n * s_n + offs_m[:, None] * s_m + offs_k[None, :]  # (BM, BK)

    running_max = tl.full((BLOCK_M, BLOCK_K), float("-inf"), dtype=tl.float32)
    for c in tl.range(0, C, BLOCK_C):
        offs_c = c + tl.arange(0, BLOCK_C)
        ptrs = base[None, :, :] + offs_c[:, None, None] * s_c  # (BC, BM, BK)
        x = tl.load(X + ptrs)
        running_max = tl.maximum(running_max, tl.max(x, axis=0))  # (BM, BK)

    result = tl.math.log2(running_max)

    out_base = n * s_n + offs_m[:, None] * s_m + offs_k[None, :]
    tl.store(OUT + out_base, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, M, K = x.shape

        out = torch.empty((N, 1, M, K), dtype=x.dtype, device=x.device)

        BLOCK_M = 8
        BLOCK_K = 16
        BLOCK_C = 8

        grid = (M // BLOCK_M, K // BLOCK_K, N)
        _max_log2_kernel[grid](
            x, out,
            N, C, M, K,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
            BLOCK_C=BLOCK_C,
        )
        return out
