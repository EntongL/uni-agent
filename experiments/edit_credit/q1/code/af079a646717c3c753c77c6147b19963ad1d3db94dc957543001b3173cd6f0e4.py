import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr, out_ptr, n_elements, repeats, nan_value, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    out_total = n_elements * repeats
    # Each output block of `repeats` rows corresponds to one input element.
    # Output index range for this program:
    start = pid * BLOCK
    end = tl.minimum(start + BLOCK, out_total)
    for i in range(start, end):
        src_idx = i // repeats
        val = tl.load(x_ptr + src_idx)
        val = tl.where(tl.isnan(val), nan_value, val)
        tl.store(out_ptr + i, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_elements = x.numel()
        out = torch.empty((n_elements * self.repeats,), dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = ((n_elements * self.repeats + BLOCK - 1) // BLOCK,)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, n_elements, self.repeats, self.nan_to_num, BLOCK=BLOCK
        )
        return out
