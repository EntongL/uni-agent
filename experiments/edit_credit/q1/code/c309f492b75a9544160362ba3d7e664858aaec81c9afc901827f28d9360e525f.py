import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_remainder_kernel(
    in_ptr,
    out_ptr,
    n_out,
    repeat_times,
    remainder_divisor,
    BLOCK: tl.constexpr,
):
    # Each program processes tiles of output elements with a fixed grid and
    # loops over tiles. The reference repeats every input element
    # `repeat_times` times along dim=0 (so out[o] == in[o // repeat_times])
    # and then takes the elementwise remainder by `remainder_divisor`.
    #
    # `remainder_divisor` is passed as a float so that the division and
    # floor are performed in floating point. PyTorch remainder uses
    # floor-division semantics (Python semantics), so reproduce the
    # floor-based remainder for a positive divisor explicitly.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for start in range(pid * BLOCK, n_out, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_out
        src = offs // repeat_times
        x = tl.load(in_ptr + src, mask=mask, other=0.0)
        y = x - remainder_divisor * tl.math.floor(x / remainder_divisor)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times: int, remainder_divisor: int):
        super().__init__()
        self.repeat_times = repeat_times
        self.remainder_divisor = remainder_divisor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_in = x.numel()
        repeat_times = self.repeat_times
        out_shape = (x.shape[0] * repeat_times, *x.shape[1:])
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        n_out = out.numel()
        if n_out == 0:
            return out
        BLOCK = 1024
        grid = (256,)
        _repeat_interleave_remainder_kernel[grid](
            x,
            out,
            n_out,
            repeat_times,
            float(self.remainder_divisor),
            BLOCK=BLOCK,
        )
        return out
