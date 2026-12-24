import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, y_ptr,
                     R, C, S,
                     BLOCK_C: tl.constexpr,
                     BLOCK_D: tl.constexpr):
    # Reference: y[r,0,s,d] = log2( max_c x[r,c,s,d] ).
    # x layout: x[r,c,s,d] at r*(C*S*D) + c*(S*D) + s*D + d.
    # y layout: y[r,0,s,d] at r*(S*D) + s*D + d.
    #
    # A [BLOCK_C, BLOCK_D] tile (rows = channel c, stride S*D; cols = d,
    # stride 1) is a 2D gather; one tl.max(axis=0) reduces it to a [BLOCK_D]
    # vector. Per-program footprint is BLOCK_C*BLOCK_D elements, kept small so
    # it fits on-chip.
    #
    # A fixed grid of 256 programs strides over rows with tl.num_programs(0):
    # program r0 owns rows r = r0, r0+step, ... (step = ceil(R/256)).
    NPROG = tl.num_programs(0)
    r0 = tl.program_id(0)

    offs_c = tl.arange(0, BLOCK_C)
    offs_d = tl.arange(0, BLOCK_D)
    mask_c = offs_c < C
    mask_cd = mask_c[:, None] & (offs_d[None, :] < D)

    step = (R + NPROG - 1) // NPROG
    r_last = tl.minimum(R, r0 + step)

    for r in range(r0, r_last, step):
        base = r * C * (S * D)                 # r*(C*S*D)
        ptrs = x_ptr + base + offs_c[:, None] * (S * D) + offs_d[None, :]
        x = tl.load(ptrs, mask=mask_cd, other=float("-inf"))
        m = tl.max(x, axis=0)                  # [BLOCK_D]
        y = tl.log2(m)
        yptrs = y_ptr + r * (S * D) + offs_d
        tl.store(yptrs, y, mask=offs_d < D)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        R, C, S, D = x.shape
        out = torch.empty((R, 1, S, D), dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_D = min(64, triton.next_power_of_2(D))
        NPROG = 256
        _max_log2_kernel[(NPROG,)](x, out, R, C, S,
                                   BLOCK_C=BLOCK_C, BLOCK_D=BLOCK_D)
        return out
