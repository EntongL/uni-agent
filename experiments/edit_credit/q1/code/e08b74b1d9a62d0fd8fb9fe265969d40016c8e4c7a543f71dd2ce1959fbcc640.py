import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr, out_ptr,
    N, REPEATS, nan_to_num,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N * REPEATS

    src_row = offs // REPEATS
    x = tl.load(x_ptr + src_row, mask=mask)
    x = tl.where(tl.math.isnan(x), nan_to_num, x)
    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        repeats = self.repeats
        if x.dim() == 1:
            N = x.shape[0]
            out = torch.empty((N * repeats,), dtype=x.dtype, device=x.device)
        else:
            N = x.shape[0]
            out = torch.empty((N * repeats,) + tuple(x.shape[1:]),
                              dtype=x.dtype, device=x.device)
        total = N * repeats
        if total == 0:
            return out
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, N, repeats, self.nan_to_num,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
