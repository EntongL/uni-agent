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
    # One program handles a tile of (M, K) for one fixed N (batch row).
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    n = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    # Base stride for a given (n, m, k):  X[n, d, m, k]
    # strides: s_n = C*M*K, s_c = M*K, s_m = K, s_k = 1
    s_n = C * M * K
    s_c = M * K
    s_m = K

    base = n * s_n + offs_m[:, None] * s_m + offs_k[None, :]

    # Iterate over the channel dim in chunks of BLOCK_C, keeping the running max.
    c0 = 0
    running_max = tl.full((BLOCK_M, BLOCK_K), float("-inf"), dtype=tl.float32)
    for c in tl.range(0, C, BLOCK_C):
        offs_c = c + tl.arange(0, BLOCK_C)
        ptrs = base[None, :, :] + offs_c[:, None, None] * s_c
        x = tl.load(X + ptrs)  # shape (BLOCK_C, BLOCK_M, BLOCK_K)
        # max over the channel axis (axis 0)
        x_max = tl.max(x, axis=0)  # shape (BLOCK_M, BLOCK_K)
        running_max = tl.maximum(running_max, x_max)

    result = tl.math.log2(running_max)

    # Store into OUT[n, 0, m, k]
    out_base = n * s_n + offs_m[:, None] * s_m + offs_k[None, :]
    tl.store(OUT + out_base, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, M, K = x.shape

        out = torch.empty((N, 1, M, K), dtype=x.dtype, device=x.device)

        BLOCK_M = 64
        BLOCK_K = 64
        BLOCK_C = 4

        grid = (M // BLOCK_M, K // BLOCK_K, N)
        _max_log2_kernel[grid](
            x, out,
            N, C, M, K,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
            BLOCK_C=BLOCK_C,
        )
        return out
