import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_nan_to_num_kernel(
    X, Y,
    repeats,
    nan_to_num_val,
    M, D,
    BLOCK_SIZE: tl.constexpr,
):
    # X: (M, D) contiguous  Y: (M * repeats, D) contiguous
    row = tl.program_id(0)
    src_row = row // repeats
    col = tl.arange(0, BLOCK_SIZE)
    mask = col < D
    ptr = X + src_row * D + col
    vals = tl.load(ptr, mask=mask, other=0.0)
    vals = tl.where(tl.math.isnan(vals), nan_to_num_val, vals)
    out_ptr = Y + row * D + col
    tl.store(out_ptr, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        repeats = self.repeats
        nan_to_num_val = self.nan_to_num

        orig_shape = x.shape
        if x.dim() == 1:
            x2d = x.reshape(1, -1)
        else:
            x2d = x.reshape(x.shape[0], -1)
        M, D = x2d.shape

        out = torch.empty((M * repeats, D), dtype=x.dtype, device=x.device)

        grid = (M * repeats,)
        _repeat_nan_to_num_kernel[grid](
            x2d, out,
            repeats,
            nan_to_num_val,
            M, D,
            BLOCK_SIZE=triton.next_power_of_2(D),
        )

        if x.dim() == 1:
            return out.reshape(-1)
        return out.reshape(M * repeats, *orig_shape[1:])
