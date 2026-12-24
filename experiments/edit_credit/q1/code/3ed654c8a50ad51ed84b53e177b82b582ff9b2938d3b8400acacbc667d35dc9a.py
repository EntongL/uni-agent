import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(
    x_ptr,
    out_ptr,
    C, K, L,
    BLOCK_T: tl.constexpr,   # number of l values handled per step
    BLOCK_C: tl.constexpr,   # c-tile size along the (strided) C axis
):
    pid = tl.program_id(0)   # encodes (m, k):  pid = m*K + k
    m = pid // K
    k = pid % K

    t_idx = tl.arange(0, BLOCK_T)                            # [BT]  l offsets within a step
    c_idx = tl.arange(0, BLOCK_C)                            # [BC]  c offsets within a tile

    mk_base = m * (C * K * L) + k * L                        # scalar

    for l0 in range(0, L, BLOCK_T):
        l = l0 + t_idx                                        # [BT]
        l_off = l[:, None]                                    # [BT, 1]
        c_off = c_idx[None, :] * (K * L)                      # [1, BC]

        mx = tl.full((BLOCK_T,), float("-inf"), tl.float32)
        for c0 in range(0, C, BLOCK_C):
            ptrs = x_ptr + mk_base + (c0 * (K * L)) + l_off + c_off  # [BT, BC]
            vals = tl.load(ptrs)
            mx = tl.maximum(mx, tl.max(vals, 1))             # [BT]
        res = tl.math.log2(mx)
        out_off = m * (K * L) + k * L + l                    # [BT]
        tl.store(out_ptr + out_off, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, C, K, L = x.shape
        out = torch.empty((M, 1, K, L), dtype=x.dtype, device=x.device)

        # C is a power of two for this operator; load the whole C axis in one tile.
        BLOCK_C = C if (C & (C - 1) == 0) else 16
        BLOCK_T = 4

        grid = (M * K,)  # 64*512 = 32768 programs, each loops over all L values
        _max_log2_kernel[grid](
            x, out, C, K, L,
            BLOCK_T=BLOCK_T, BLOCK_C=BLOCK_C,
        )
        return out
