import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr, out_ptr, n, repeats, nan_to_num,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one output element
    idx = pid
    if idx < n * repeats:
        src_idx = idx // repeats
        val = tl.load(x_ptr + src_idx)
        val = tl.where(tl.isnan(val), nan_to_num, val)
        tl.store(out_ptr + idx, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        out = torch.empty(n * self.repeats, dtype=x.dtype, device=x.device)
        grid = (n * self.repeats,)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, n, self.repeats, self.nan_to_num,
            BLOCK=1,
        )
        return out
