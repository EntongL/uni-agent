import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr,
                     N, C, S, D,
                     BLOCK_D: tl.constexpr):
    # Fixed grid of NUM_PROGS programs. Each program handles a contiguous
    # stride of (n, s) tiles, reducing the full C axis per (n, s) row and
    # writing log2(max) into out[n, 0, s, :].
    NUM_PROGS = tl.num_programs(0)
    pid = tl.program_id(0)

    total = N * S
    step = NUM_PROGS
    dmask = tl.arange(0, BLOCK_D) < D
    for t in range(pid, total, step):
        n = t // S
        s = t % S
        base = x_ptr + n * (C * D) + s * D
        outb = out_ptr + n * D + s * D
        for dc in range(0, D, BLOCK_D):
            d = dc + tl.arange(0, BLOCK_D)
            m = d < D
            xb = tl.load(base + d, mask=m, other=float("-inf"))
            acc = tl.max(xb, 0)
            for i in range(1, C):
                xb = tl.load(base + i * D + d, mask=m, other=float("-inf"))
                acc = tl.maximum(acc, tl.max(xb, 0))
            tl.store(outb + d, tl.log2(acc), mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, S, D = x.shape
        out = torch.empty((N, 1, S, D), device=x.device, dtype=x.dtype)
        NUM_PROGS = 256
        _max_log2_kernel[(NUM_PROGS,)](x, out, N, C, S, D, BLOCK_D=64)
        return out
