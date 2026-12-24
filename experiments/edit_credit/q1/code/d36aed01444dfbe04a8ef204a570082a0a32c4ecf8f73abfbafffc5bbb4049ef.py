import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_dim0_kernel(x_ptr, out_ptr, R,
                                   M, N,
                                   BLOCK_SIZE: tl.constexpr):
    """
    out shape: (M * R, N)
    x   shape: (M, N)
    out[m*R + r, n] = x[m, n]
    Each program handles one row m of x and writes R consecutive output rows.
    """
    m = tl.program_id(0)
    x_row = x_ptr + m * N
    out_base = out_ptr + (m * R) * N

    for r in tl.static_range(R):
        row_off = r * N
        for n0 in tl.range(0, N, BLOCK_SIZE):
            offs = n0 + tl.arange(0, BLOCK_SIZE)
            mask = offs < N
            vals = tl.load(x_row + offs, mask=mask)
            tl.store(out_base + row_off + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = self.repeat_times
        x = torch.clone(x)
        M, N = x.shape
        out = torch.empty((M * R, N), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1024
        _repeat_interleave_dim0_kernel[(M,)](
            x, out, R, M, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
