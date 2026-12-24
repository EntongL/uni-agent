import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr, out_ptr, n, repeats, nan_to_num, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    vals = tl.load(x_ptr + i, mask=mask, other=0.0)
    vals = tl.where(tl.isnan(vals), nan_to_num, vals)
    # Each source element i is written to repeats consecutive output slots.
    for r in range(repeats):
        out_idx = i * repeats + r
        tl.store(out_ptr + out_idx, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        out = torch.empty((n * self.repeats,), dtype=x.dtype, device=x.device)
        BLOCK = 64
        grid = ((n + BLOCK - 1) // BLOCK,)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, n, self.repeats, self.nan_to_num, BLOCK=BLOCK
        )
        return out
