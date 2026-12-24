import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_remainder_kernel(
    x_ptr,
    out_ptr,
    total,
    cols,
    repeat_times,
    remainder_divisor,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    rd = tl.full([1], remainder_divisor, tl.float32)
    # Each program owns a contiguous span of the flat output (pid*BLOCK),
    # advanced by nprog*BLOCK per iteration.  This contiguous tiling is what
    # the working sibling kernels use; the strided (pid, total, stride) loop
    # miscomputes element addresses on this target for later iterations.
    for base in range(pid * BLOCK, total, nprog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        out_row = offs // cols
        out_col = offs % cols
        src_row = out_row // repeat_times
        x_off = src_row * cols + out_col
        val = tl.load(x_ptr + x_off, mask=mask)
        # torch.remainder(x, d) = x - floor(x / d) * d  (sign of the divisor).
        q = tl.math.floor(val / rd)
        res = val - q * rd
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times: int, remainder_divisor: int):
        super(ModelNew, self).__init__()
        self.repeat_times = repeat_times
        self.remainder_divisor = remainder_divisor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_rows, cols = x.shape
        out_rows = n_rows * self.repeat_times
        out = torch.empty((out_rows, cols), dtype=x.dtype, device=x.device)

        total = out_rows * cols
        BLOCK = 1024
        grid = (256,)

        _repeat_interleave_remainder_kernel[grid](
            x,
            out,
            total,
            cols,
            self.repeat_times,
            self.remainder_divisor,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
