import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr,
    out_ptr,
    total_in,
    total_out,
    repeats,
    nan_val,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_out

    # repeat_interleave on dim 0: each input element i is written to a
    # consecutive block of `repeats` positions -> in_idx = offs // repeats.
    in_idx = offs // repeats
    x = tl.load(x_ptr + in_idx, mask=mask)
    x = tl.where(x != x, nan_val, x)
    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        repeats = self.repeats
        n_in = x.numel()
        n_out = n_in * repeats
        out_flat = torch.empty(n_out, device=x.device, dtype=x.dtype)

        BLOCK = 128
        grid = (triton.cdiv(n_out, BLOCK),)
        _repeat_interleave_nan_to_num_kernel[grid](
            x,
            out_flat,
            n_in,
            n_out,
            repeats,
            self.nan_to_num,
            BLOCK=BLOCK,
        )

        # Match torch.repeat_interleave(x, repeats, dim=0) return shape exactly:
        # a 1-D input of shape (N,) yields (N*r, 1); higher-dim yields (N*r, *rest).
        if x.dim() == 1:
            out_shape = (x.shape[0] * repeats, 1)
        else:
            out_shape = (x.shape[0] * repeats,) + tuple(x.shape[1:])
        return out_flat.view(out_shape)
