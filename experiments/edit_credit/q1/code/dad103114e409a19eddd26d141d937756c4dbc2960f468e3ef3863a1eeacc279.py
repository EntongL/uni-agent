import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_dim0_kernel(x_ptr, out_ptr,
                                   R: tl.constexpr,
                                   C,
                                   BLOCK_SIZE: tl.constexpr):
    """
    x   shape: (M, C)   (row-major, C = product of dims[1:])
    out shape: (M * R, C)
    out[m*R + r, c] = x[m, c]
    Each program handles one row m of x and writes R consecutive output rows.
    """
    m = tl.program_id(0)
    x_row = x_ptr + m * C
    out_base = out_ptr + (m * R) * C

    for r in tl.static_range(R):
        row_off = r * C
        for c0 in tl.range(0, C, BLOCK_SIZE):
            offs = c0 + tl.arange(0, BLOCK_SIZE)
            mask = offs < C
            vals = tl.load(x_row + offs, mask=mask)
            tl.store(out_base + row_off + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = self.repeat_times
        x = torch.clone(x)
        M = x.shape[0]
        C = int(x.numel() // M)
        out = torch.empty((M * R,) + tuple(x.shape[1:]),
                          dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1024
        _repeat_interleave_dim0_kernel[(M,)](
            x, out, R, C,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
