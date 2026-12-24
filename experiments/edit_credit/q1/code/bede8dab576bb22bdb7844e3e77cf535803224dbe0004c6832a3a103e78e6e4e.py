import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, y_ptr,
                     C, S, D,
                     R_PER,
                     BLOCK_C: tl.constexpr,
                     BLOCK_S: tl.constexpr,
                     BLOCK_D: tl.constexpr):
    # Each program handles R_PER rows (r = r0 + rb) and a fixed (s, d) tile.
    # x layout: x[r, c, s, d] at r*(C*S*D) + c*(S*D) + s*D + d.
    # y layout: y[r, 0, s, d] at r*(S*D) + s*D + d.
    # The channel (c) axis is the reduction axis, contiguous in memory with
    # stride S*D, so a [BLOCK_C, BLOCK_D] tile is a 2D gather and a single
    # tl.max(axis=0) reduces it to a [BLOCK_D] vector.

    r0 = tl.program_id(0) * R_PER
    s0 = tl.program_id(1) * BLOCK_S
    d0 = tl.program_id(2) * BLOCK_D

    offs_c = tl.arange(0, BLOCK_C)
    offs_s = tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, BLOCK_D)

    mask_c = offs_c < C
    mask_s = offs_s < S
    mask_d = offs_d < D
    mask_cd = mask_c[:, None] & mask_d[None, :]
    mask_sd = mask_s[:, None] & mask_d[None, :]

    for rb in range(0, R_PER):
        r = r0 + rb
        # base offset for row r, s=s0, d=d0: r*(C*S*D) + s0*D + d0
        base = r * (C * S * D) + s0 * D + d0
        # 2D tile: rows = channel c, cols = d. stride along c is S*D.
        ptrs = x_ptr + base + offs_c[:, None] * (S * D) + offs_d[None, :]
        x = tl.load(ptrs, mask=mask_cd, other=float("-inf"))
        m = tl.max(x, axis=0)            # [BLOCK_D]
        y = tl.log2(m)
        ybase = r * (S * D) + s0 * D + d0
        yptrs = y_ptr + ybase + offs_s[:, None] * D + offs_d[None, :]
        tl.store(yptrs, y[None, :], mask=mask_sd)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        R, C, S, D = x.shape
        out = torch.empty((R, 1, S, D), dtype=x.dtype, device=x.device)

        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_D = min(64, triton.next_power_of_2(D))
        BLOCK_S = min(64, triton.next_power_of_2(S))

        R_PER = max(1, (R + 511) // 512)
        n_r = (R + R_PER - 1) // R_PER
        n_s = (S + BLOCK_S - 1) // BLOCK_S
        n_d = (D + BLOCK_D - 1) // BLOCK_D

        _max_log2_kernel[(n_r, n_s, n_d)](x, out, C, S, D, R_PER,
                                          BLOCK_C=BLOCK_C,
                                          BLOCK_S=BLOCK_S, BLOCK_D=BLOCK_D)
        return out
