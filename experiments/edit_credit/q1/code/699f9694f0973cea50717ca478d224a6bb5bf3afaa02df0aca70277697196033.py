import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr, out_ptr,
    n, repeats,
    nan_to_num,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n

    src_idx = offs // repeats
    src = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
    val = tl.where(tl.math.isnan(src), nan_to_num, src)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        out = torch.empty((n * self.repeats,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n * self.repeats, BLOCK_SIZE),)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, n, self.repeats, self.nan_to_num,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
