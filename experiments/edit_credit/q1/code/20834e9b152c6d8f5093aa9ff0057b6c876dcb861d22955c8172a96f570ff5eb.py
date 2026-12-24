import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(x_ptr, out_ptr, n, repeats, nan_to_num, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    out_idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = out_idx < n * repeats
    src_idx = out_idx // repeats
    src_idx = tl.minimum(src_idx, n - 1)
    x = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
    x = tl.where(tl.isnan(x), nan_to_num, x)
    tl.store(out_ptr + out_idx, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        out = torch.empty((n * self.repeats,), device=x.device, dtype=x.dtype)
        BLOCK = 64
        grid = (triton.cdiv(n * self.repeats, BLOCK),)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, n, self.repeats, self.nan_to_num, BLOCK=BLOCK,
        )
        return out.reshape(-1)
