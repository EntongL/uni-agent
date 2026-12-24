import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr, out_ptr, x_len, repeats, nan_value,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    out_len = x_len * repeats
    for off in range(pid * BLOCK, out_len, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < out_len
        src = idx // repeats
        val = tl.load(x_ptr + src, mask=mask, other=0.0)
        val = tl.where(tl.isnan(val), nan_value, val)
        tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty((x.shape[0] * self.repeats,), dtype=x.dtype, device=x.device)
        grid = (256,)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, x.shape[0], self.repeats, self.nan_to_num,
            BLOCK=64,
        )
        return out
