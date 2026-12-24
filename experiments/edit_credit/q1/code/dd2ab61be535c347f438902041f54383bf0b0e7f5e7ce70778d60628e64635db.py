import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(
    x_ptr,
    out_ptr,
    K, L,
    ROW,           # = (C*L) // BLOCK_R  (loop iterations over the flattened c*l block)
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_l = tl.program_id(2)

    m_idx = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)          # [BM]
    r_idx = tl.arange(0, BLOCK_R)                            # [BR]

    CL = ROW * BLOCK_R                                       # = C * L
    m_part = m_idx[:, None] * (CL * K * L)                   # [BM, 1]
    k_part = (pid_k * K + pid_l) * L                         # scalar
    r_part = r_idx[None, :]                                  # [1, BR]

    # out[m, 0, k, l] -> m*(K*L) + k*L + l
    out_off = m_idx * (K * L) + (pid_k * K + pid_l) * L      # [BM]

    mx = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    for i in range(ROW):
        ptrs = x_ptr + m_part + k_part + i * BLOCK_R + r_part  # [BM, BR]
        vals = tl.load(ptrs)
        mx = tl.maximum(mx, tl.max(vals, 1))                  # [BM]

    res = tl.math.log2(mx)                                    # [BM]
    tl.store(out_ptr + out_off, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, C, K, L = x.shape
        out = torch.empty((M, 1, K, L), dtype=x.dtype, device=x.device)

        BLOCK_M = 8
        BLOCK_R = 128

        CL = C * L
        ROW = CL // BLOCK_R
        grid = (M // BLOCK_M, K, L)

        _max_log2_kernel[grid](
            x, out, K, L, ROW,
            BLOCK_M=BLOCK_M, BLOCK_R=BLOCK_R,
        )
        return out
