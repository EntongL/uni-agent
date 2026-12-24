import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, y_ptr,
                     R, C, S,
                     BLOCK_C: tl.constexpr,
                     D: tl.constexpr):
    # x layout: x[r, c, s, d] at r*(C*S*D) + c*(S*D) + s*D + d.
    # y layout: y[r, 0, s, d] at r*(S*D) + s*D + d.
    # The channel (c) axis is the reduction axis; its stride is S*D, so a
    # single [BLOCK_C, D] tile (rows = channel c, cols = d) is a 2D gather and
    # one tl.max(axis=0) reduces it to a [D] vector.
    #
    # A fixed grid of 256 programs loops over rows with tl.num_programs(0);
    # each program owns a strided set of rows (r = r0 + step).
    NPROG = tl.num_programs(0)
    r0 = tl.program_id(0)

    offs_c = tl.arange(0, BLOCK_C)
    offs_d = tl.arange(0, D)
    mask_c = offs_c < C

    step = (R + NPROG - 1) // NPROG
    r_last = tl.minimum(R, r0 + step)

    for r in range(r0, r_last, step):
        # base offset for row r, s=0, d=0: r*(C*S*D) = r*C*(S*D)
        base = r * C * (S * D)
        # 2D tile: rows = channel c (stride S*D), cols = d (stride 1).
        ptrs = x_ptr + base + offs_c[:, None] * (S * D) + offs_d[None, :]
        x = tl.load(ptrs, mask=mask_c[:, None], other=float("-inf"))
        m = tl.max(x, axis=0)            # [D]
        y = tl.log2(m)
        # y[r, 0, s, d] at r*(S*D) + s*D + d ; [D] vector -> [1, D] row tile.
        yptrs = y_ptr + r * (S * D) + offs_d
        tl.store(yptrs, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        R, C, S, D = x.shape
        out = torch.empty((R, 1, S, D), dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        NPROG = 256
        _max_log2_kernel[(NPROG,)](x, out, R, C, S,
                                   BLOCK_C=BLOCK_C, D=D)
        return out
