import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    X,
    Y,
    nan_val,
    N,          # number of source rows
    R,          # repeats per row
    M,          # number of columns (elements per row)
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N * R:
        return
    src = row // R
    # each row of output is a copy of src row of input
    offs = tl.arange(0, BLOCK_M)
    mask = offs < M
    val = tl.load(X + src * M + offs, mask=mask)
    val = tl.where(tl.math.isnan(val), nan_val, val)
    tl.store(Y + row * M + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M = x.shape[0]
        N = x.numel() // M
        R = self.repeats
        y = torch.empty((N * R, M), dtype=x.dtype, device=x.device)
        BLOCK_M = max(16, triton.next_power_of_2(M))
        grid = (N * R,)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, y, float(self.nan_to_num), N, R, M, BLOCK_M=BLOCK_M
        )
        return y
