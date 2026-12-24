import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr, out_ptr, numel, repeats, nan_value,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Each output row corresponds to an input row i = out_row // repeats
    # We process one output row per program.
    out_row = pid
    in_row = out_row // repeats
    val = tl.load(x_ptr + in_row)
    val = tl.where(tl.isnan(val), nan_value, val)
    # Write to repeats consecutive output positions
    for r in tl.range(0, repeats):
        tl.store(out_ptr + out_row * repeats + r, val)


@triton.jit
def _repeat_interleave_nan_to_num_kernel2(
    x_ptr, out_ptr, numel, repeats, nan_value,
    BLOCK: tl.constexpr,
):
    # Each program handles one input row, writing `repeats` outputs.
    in_row = tl.program_id(0)
    val = tl.load(x_ptr + in_row)
    val = tl.where(tl.isnan(val), nan_value, val)
    for r in tl.range(0, repeats):
        tl.store(out_ptr + in_row * repeats + r, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1)
        numel = x.numel()
        out = torch.empty((numel * self.repeats,), dtype=x.dtype, device=x.device)
        grid = (numel,)
        _repeat_interleave_nan_to_num_kernel2[grid](
            x, out, numel, self.repeats, self.nan_to_num,
            BLOCK=1,
        )
        return out.reshape(-1)
