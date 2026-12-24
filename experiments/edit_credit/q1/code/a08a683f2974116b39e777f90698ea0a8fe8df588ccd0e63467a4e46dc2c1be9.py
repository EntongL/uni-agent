import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr,
                     N, C, S, D,
                     BC: tl.constexpr, BD: tl.constexpr):
    # Fixed grid of NUM_PROGS programs. Each program handles a contiguous
    # stride of (n, s) rows. For each (n, s) row it loads a full [C, BD]
    # tile (contiguous channels x contiguous d), reduces max along the
    # channel axis (axis 0), applies log2, and writes into out[n, 0, s, d].
    NUM_PROGS = tl.num_programs(0)
    pid = tl.program_id(0)

    total = N * S
    step = NUM_PROGS
    c_off = tl.arange(0, BC)
    d_off = tl.arange(0, BD)
    for t in range(pid, total, step):
        n = t // S
        s = t % S
        base = x_ptr + n * (C * D) + s * D
        outb = out_ptr + n * D + s * D
        for dc in range(0, D, BD):
            d = dc + d_off
            m = (c_off[:, None] < C) & (d[None, :] < D)
            x2d = tl.load(base + c_off[:, None] * D + d[None, :], mask=m, other=float("-inf"))
            mrow = tl.max(x2d, axis=0)
            tl.store(outb + d, tl.log2(mrow), mask=d < D)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, S, D = x.shape
        out = torch.empty((N, 1, S, D), device=x.device, dtype=x.dtype)
        NUM_PROGS = 256
        _max_log2_kernel[(NUM_PROGS,)](x, out, N, C, S, D, BC=128, BD=32)
        return out
