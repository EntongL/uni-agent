import torch
import triton
import triton.language as tl


@triton.jit
def _neg_nan_to_num_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = -x
    # nan_to_num: nan -> 0, +inf -> +max, -inf -> -max
    y = tl.where(y != y, 0.0, y)
    y = tl.where(y == float('inf'), 1.7976931348623157e308, y)
    y = tl.where(y == float('-inf'), -1.7976931348623157e308, y)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _neg_nan_to_num_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
