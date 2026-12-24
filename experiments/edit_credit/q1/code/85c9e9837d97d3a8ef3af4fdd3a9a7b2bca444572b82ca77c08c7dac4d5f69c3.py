import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(
    x_ptr,
    out_ptr,
    M, C, K, L,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_l = tl.program_id(2)

    m_start = pid_m * BLOCK_M
    k_start = pid_k * BLOCK_K

    m_off = m_start + tl.arange(0, BLOCK_M)
    k_off = k_start + tl.arange(0, BLOCK_K)

    # Stride for (M, C, K, L): c -> K*L, m -> C*K*L, k -> L, l -> 1
    base = pid_l + m_off[:, None] * (C * K * L) + k_off[None, :] * L
    ptrs = x_ptr + base[:, :, None] + tl.arange(0, C)[None, None, :] * (K * L)

    vals = tl.load(ptrs)  # [BLOCK_M, BLOCK_K, C]

    mx = tl.max(vals, 2)  # [BLOCK_M, BLOCK_K]
    res = tl.math.log2(mx)

    out_base = pid_l + m_off[:, None] * (K * L) + k_off[None, :] * L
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
        _max_log2_kernel[grid](
            x, out,
            M, C, K, L,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
        )
        return out
