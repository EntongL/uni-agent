import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr, out_ptr, n, repeats, nan_val, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    mask = idx < n
    val = tl.load(x_ptr + idx, mask=mask, other=0.0)
    val = tl.where(tl.isnan(val), nan_val, val)
    out_row = row * repeats
    for r in tl.range(0, repeats):
        tl.store(out_ptr + (out_row + r) * n + idx, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.shape[0]
        repeats = int(self.repeats)
        out = torch.empty((n * repeats,), dtype=x.dtype, device=x.device)
        block = triton.next_power_of_2(n)
        _repeat_interleave_nan_to_num_kernel[(n,)](
            x, out, n, repeats, self.nan_to_num, BLOCK=block
        )
        return out
