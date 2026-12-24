import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr,
    out_ptr,
    N,          # number of source elements
    REPEATS,    # repeat count (compile-time constant)
    nan_value,  # value to substitute for NaN
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N * REPEATS

    src_idx = offs // REPEATS
    x = tl.load(x_ptr + src_idx, mask=mask)
    x = tl.where(tl.math.isnan(x), nan_value, x)
    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        repeats = self.repeats
        nan_value = self.nan_to_num

        x = x.contiguous()
        N = x.numel()
        out = torch.empty((N * repeats,), dtype=x.dtype, device=x.device)

        if N == 0 or repeats == 0:
            return out

        BLOCK_SIZE = 256
        grid = (triton.cdiv(N * repeats, BLOCK_SIZE),)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, N, repeats, nan_value, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
