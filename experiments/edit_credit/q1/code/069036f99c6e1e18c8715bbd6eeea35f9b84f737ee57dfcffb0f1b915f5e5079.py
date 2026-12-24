import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr, out_ptr, n, repeats, nan_to_num, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    start = pid * BLOCK
    if start >= n:
        return
    offs = start + tl.arange(0, BLOCK)
    mask = offs < n
    # each output row i maps to input row i // repeats
    src_idx = offs // repeats
    vals = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
    vals = tl.where(tl.isnan(vals), nan_to_num, vals)
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        out = torch.empty((n * self.repeats,), dtype=x.dtype, device=x.device)
        BLOCK = 256
        grid = (triton.cdiv(n * self.repeats, BLOCK),)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, n, self.repeats, self.nan_to_num, BLOCK=BLOCK
        )
        return out
