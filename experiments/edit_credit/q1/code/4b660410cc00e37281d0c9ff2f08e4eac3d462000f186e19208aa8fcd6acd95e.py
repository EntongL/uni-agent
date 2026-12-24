import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr, out_ptr, n_elements, repeats, nan_to_num, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    out_start = pid * BLOCK
    out_end = tl.minimum(out_start + BLOCK, n_elements * repeats)
    for i in range(out_start, out_end, BLOCK):
        src_idx = i // repeats
        x = tl.load(x_ptr + src_idx)
        x = tl.where(tl.isnan(x), nan_to_num, x)
        tl.store(out_ptr + i, x)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(
            (x.shape[0] * self.repeats, *x.shape[1:]),
            dtype=x.dtype,
            device=x.device,
        )
        n_elements = x.shape[0]
        grid = (triton.cdiv(n_elements * self.repeats, 256),)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, n_elements, self.repeats, self.nan_to_num, BLOCK=256
        )
        return out
