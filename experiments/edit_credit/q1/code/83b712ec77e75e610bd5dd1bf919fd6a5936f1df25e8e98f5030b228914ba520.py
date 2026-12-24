import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(x_ptr, y_ptr, min_ptr, or_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    mn = tl.minimum(x, y)
    o = tl.logical_or(x > 0.5, y > 0.5)
    tl.store(min_ptr + offs, mn, mask=mask)
    tl.store(or_ptr + offs, o, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        x = input1.contiguous()
        y = input2.contiguous()
        out1 = torch.empty_like(x)
        out2 = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_or_kernel[grid](x, y, out1, out2, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out1, out2
