import torch
import triton
import triton.language as tl


@triton.jit
def _log2_where_kernel(x_ptr, y_ptr, n_elements, threshold, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.log2(x)
    out = tl.where(y > threshold, y, 0.0)
    tl.store(y_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold: float):
        super(ModelNew, self).__init__()
        self.threshold = threshold

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_where_kernel[grid](x, y, n_elements, self.threshold, BLOCK_SIZE=BLOCK_SIZE)
        return y
