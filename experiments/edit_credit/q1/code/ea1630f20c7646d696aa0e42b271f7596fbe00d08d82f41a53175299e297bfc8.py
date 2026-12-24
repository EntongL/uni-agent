import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, y_ptr,
                     R, C, S, D,
                     BLOCK_C: tl.constexpr,
                     BLOCK_D: tl.constexpr):
    # Reference: y[r, 0, s, d] = log2( max_c x[r, c, s, d] ).
    # x layout: x[r, c, s, d] at r*(C*S*D) + c*(S*D) + s*D + d.
    # y layout: y[r, 0, s, d] at r*(S*D) + s*D + d.
    #
    # Per (r, s, d0) the kernel gathers one [BLOCK_C, BLOCK_D] tile
    # (rows = channel c, stride S*D; cols = d, stride 1) and reduces the
    # channel axis with a single tl.max(axis=0) -> [BLOCK_D]. Per-program
    # on-chip footprint is BLOCK_C*BLOCK_D elements (kept small to fit the
    # NPU local buffer).
    #
    # A fixed grid of NPROG programs loops over (r, s, d0) in row-major order
    # via tl.num_programs(0); program i handles every NPROG-th (r,s,d0) slot.
    NPROG = tl.num_programs(0)
    pid = tl.program_id(0)

    offs_c = tl.arange(0, BLOCK_C)
    offs_d = tl.arange(0, BLOCK_D)
    mask_c = offs_c < C
    mask_d = offs_d < D

    # total (r, s, d0) slots; d0 steps by BLOCK_D
    n_ds = (D + BLOCK_D - 1) // BLOCK_D
    total = R * S * n_ds

    for k in range(pid, total, NPROG):
        r = k // (S * n_ds)
        rem = k - r * (S * n_ds)
        s = rem // n_ds
        d0 = (rem - s * n_ds) * BLOCK_D

        # x[r, c, s, d0+dd] at r*(C*S*D) + c*(S*D) + s*D + d0 + dd
        base = r * (C * S * D) + s * D + d0
        ptrs = x_ptr + base + offs_c[:, None] * (S * D) + offs_d[None, :]
        x = tl.load(ptrs, mask=mask_c[:, None] & mask_d[None, :],
                    other=float("-inf"))
        m = tl.max(x, axis=0)            # [BLOCK_D]
        y = tl.log2(m)
        # y[r, 0, s, d0+dd] at r*(S*D) + s*D + d0 + dd
        yptrs = y_ptr + r * (S * D) + s * D + d0 + offs_d
        tl.store(yptrs, y, mask=mask_d)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        R, C, S, D = x.shape
        out = torch.empty((R, 1, S, D), dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_D = triton.next_power_of_2(D)
        NPROG = 256
        _max_log2_kernel[(NPROG,)](x, out, R, C, S, D,
                                   BLOCK_C=BLOCK_C, BLOCK_D=BLOCK_D)
        return out
