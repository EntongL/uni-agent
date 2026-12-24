import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(x_ptr, y_ptr, min_ptr, or_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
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
        shape = x.shape
        N = x.numel()
        output1 = torch.empty_like(x)
        output2 = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _min_or_kernel[grid](x, y, output1, output2, N, BLOCK_SIZE=BLOCK_SIZE)
        return output1.view(shape), output2.view(shape)
