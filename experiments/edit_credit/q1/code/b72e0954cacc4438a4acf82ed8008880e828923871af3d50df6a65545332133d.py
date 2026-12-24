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
    vals = tl.where(vals != vals, nan_to_num_val, vals)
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

        # Flatten the trailing dims into D, keeping dim 0 as the repeat axis.
        if x.dim() == 0:
            x2d = x.reshape(1, 1)
            out_shape = (repeats, 1)
        else:
            M = x.shape[0]
            D = int(x.numel() // M)
            x2d = x.reshape(M, D)
            out_shape = (M * repeats,) + tuple(x.shape[1:])

        out = torch.empty((out_shape[0], D), dtype=x.dtype, device=x.device)

        grid = (out_shape[0],)
        _repeat_nan_to_num_kernel[grid](
            x2d, out,
            repeats,
            nan_to_num_val,
            M, D,
            BLOCK_SIZE=triton.next_power_of_2(D),
        )

        return out.reshape(out_shape)
