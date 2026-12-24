import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr, out_ptr, n, repeats, nan_to_num, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    row = pid * BLOCK
    offs = row + tl.arange(0, BLOCK)
    mask = offs < n
    src = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # expand each element into `repeats` consecutive output rows
    out_row = offs * repeats
    for r in range(repeats):
        idx = out_row + r
        omask = idx < n * repeats
        val = tl.where(tl.isnan(src), nan_to_num, src)
        tl.store(out_ptr + idx, val, mask=omask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.shape[0]
        out = torch.empty((n * self.repeats,), device=x.device, dtype=x.dtype)
        grid = (1,)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, n, self.repeats, self.nan_to_num, BLOCK=4
        )
        return out
