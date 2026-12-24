import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr,
    out_ptr,
    N,
    repeats,
    nan_val,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N * repeats
    src = offs // repeats
    x = tl.load(x_ptr + src, mask=mask)
    x = tl.where(tl.isnan(x), nan_val, x)
    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.shape[0]
        out = torch.empty((N * self.repeats,), dtype=x.dtype, device=x.device)
        total = N * self.repeats
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, N, self.repeats, self.nan_to_num, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
