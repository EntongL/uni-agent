import torch
import triton
import triton.language as tl


@triton.jit
def _logical_and_ne_kernel(x_ptr, out_ptr, n, threshold1, threshold2, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    mask1 = (x >= threshold1) & (x < threshold2)
    mask2 = x != 0
    result = mask1 & mask2
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, threshold1, threshold2):
        super(ModelNew, self).__init__()
        self.threshold1 = threshold1
        self.threshold2 = threshold2

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _logical_and_ne_kernel[grid](
            x, out, n, self.threshold1, self.threshold2, BLOCK=BLOCK
        )
        return out
