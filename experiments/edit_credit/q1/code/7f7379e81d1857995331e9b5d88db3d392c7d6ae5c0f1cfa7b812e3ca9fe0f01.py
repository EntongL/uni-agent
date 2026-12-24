import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_remainder_kernel(
    x_ptr,
    out_ptr,
    n_in,
    cols,
    repeat_times,
    remainder_divisor,
    BLOCK: tl.constexpr,
):
    # Each program handles one row of the input. Output rows for this input
    # row are at [row * repeat_times, (row + 1) * repeat_times).
    row = tl.program_id(0)
    if row >= n_in:
        return
    cols_off = tl.arange(0, BLOCK)
    mask = cols_off < cols
    x = tl.load(x_ptr + row * cols + cols_off, mask=mask, other=0.0)
    # PyTorch remainder: result has the sign of the dividend (x).
    val = x - remainder_divisor * tl.floor(x / remainder_divisor)
    base = row * repeat_times
    for r in range(repeat_times):
        tl.store(out_ptr + (base + r) * cols + cols_off, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times: int, remainder_divisor: int):
        super().__init__()
        self.repeat_times = repeat_times
        self.remainder_divisor = remainder_divisor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_in, cols = x.shape
        out = torch.empty((n_in * self.repeat_times, cols), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(cols)
        grid = (n_in,)
        _repeat_interleave_remainder_kernel[grid](
            x,
            out,
            n_in,
            cols,
            self.repeat_times,
            self.remainder_divisor,
            BLOCK=BLOCK,
        )
        return out
