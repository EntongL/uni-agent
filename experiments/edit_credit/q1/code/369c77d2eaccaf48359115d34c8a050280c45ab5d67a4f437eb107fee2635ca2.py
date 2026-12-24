import torch
import triton
import triton.language as tl


@triton.jit
def _neg_nan_to_num_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x = -x
    # nan_to_num defaults: nan->0, posinf->max, neginf->-max
    x = tl.where(tl.isnan(x), 0.0, x)
    x = tl.where(x == float('inf'), 1.7976931348623157e308, x)
    x = tl.where(x == float('-inf'), -1.7976931348623157e308, x)
    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(N, BLOCK),)
        _neg_nan_to_num_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
