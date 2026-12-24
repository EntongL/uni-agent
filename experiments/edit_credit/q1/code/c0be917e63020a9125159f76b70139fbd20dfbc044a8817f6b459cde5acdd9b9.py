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
    # C is not a power of two; loop over C in tiles.
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_l = tl.program_id(2)

    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    k_off = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    m_base = m_off[:, None] * (C * K * L)
    k_base = k_off[None, :] * L
    l_off = pid_l

    mx = tl.full((BLOCK_M, BLOCK_K), float("-inf"), tl.float32)
    for c0 in range(0, C, BLOCK_C):
        c_off = c0 + tl.arange(0, BLOCK_C)
        ptrs = x_ptr + l_off + m_base[:, :, None] + k_base[:, None, :] + c_off[None, None, :] * (K * L)
        vals = tl.load(ptrs)
        tile_max = tl.max(vals, 2)  # [BLOCK_M, BLOCK_K]
        mx = tl.maximum(mx, tile_max)

    res = tl.math.log2(mx)
    out_base = l_off + m_off[:, None] * (K * L) + k_off[None, :] * L
    tl.store(out_ptr + out_base, res)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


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
            _max_log2_loop_kernel[grid](
                x, out, C, K, L,
                BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_C=C,
            )
        else:
            _max_log2_loop_kernel[grid](
                x, out, C, K, L,
                BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_C=64,
            )
        return out
