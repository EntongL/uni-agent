import torch
import triton
import triton.language as tl


@triton.jit
def _logical_or_where_kernel(x_ptr, out_ptr, n_elements, threshold1, threshold2, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.where((x > threshold1) | (x > threshold2), x, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold1, threshold2):
        super().__init__()
        self.threshold1 = threshold1
        self.threshold2 = threshold2

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _logical_or_where_kernel[grid](
            x, out, n_elements, self.threshold1, self.threshold2, BLOCK=BLOCK
        )
        return out
