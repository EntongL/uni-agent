import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr, out_ptr, n_elements, repeats, nan_to_num, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    out_idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = out_idx < (n_elements * repeats)
    src_idx = out_idx // repeats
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
        n_elements = x.numel()
        out = torch.empty((n_elements * self.repeats, *x.shape[1:]),
                          dtype=x.dtype, device=x.device)
        block = 256
        grid = ((n_elements * self.repeats + block - 1) // block,)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, n_elements, self.repeats, self.nan_to_num, BLOCK=block
        )
        return out
