import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_loop_kernel(
    x_ptr,
    out_ptr,
    C, K, L,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Reduce over the C axis (dim=1), looping in tiles of BLOCK_C when C is not a
    # power of two. Output shape is [M, 1, K, L] = log2(max over C).
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_l = tl.program_id(2)

    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)          # [BLOCK_M]
    k_off = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)          # [BLOCK_K]

    # Strides for x [M, C, K, L]: m -> C*K*L, c -> K*L, k -> L, l -> 1
    m_part = m_off[:, None, None] * (C * K * L)              # [BLOCK_M, 1, 1]
    k_part = k_off[None, :, None] * L                        # [1, BLOCK_K, 1]
    l_part = pid_l                                           # scalar

    mx = tl.full((BLOCK_M, BLOCK_K), float("-inf"), tl.float32)
    for c0 in range(0, C, BLOCK_C):
        c_off = c0 + tl.arange(0, BLOCK_C)                   # [BLOCK_C]
        c_part = c_off[None, None, :] * (K * L)              # [1, 1, BLOCK_C]
        ptrs = x_ptr + l_part + m_part + k_part + c_part     # [BLOCK_M, BLOCK_K, BLOCK_C]
        vals = tl.load(ptrs)
        tile_max = tl.max(vals, 2)                           # [BLOCK_M, BLOCK_K]
        mx = tl.maximum(mx, tile_max)

    res = tl.math.log2(mx)                                   # [BLOCK_M, BLOCK_K]

    out_m = m_off[:, None] * (K * L)                         # [BLOCK_M, 1]
    out_k = k_off[None, :] * L                               # [1, BLOCK_K]
    tl.store(out_ptr + pid_l + out_m + out_k, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, C, K, L = x.shape
        out = torch.empty((M, 1, K, L), dtype=x.dtype, device=x.device)

        BLOCK_M = 8
        BLOCK_K = 64

        grid = (M // BLOCK_M, K // BLOCK_K, L)

        if C & (C - 1) == 0:
            BLOCK_C = C
        else:
            BLOCK_C = 64

        _max_log2_loop_kernel[grid](
            x, out, C, K, L,
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_C=BLOCK_C,
        )
        return out
