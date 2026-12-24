import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(X, Y, MinOut, OrOut, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    m = tl.minimum(x, y)
    o = tl.logical_or(x > 0.5, y > 0.5)
    tl.store(MinOut + offs, m, mask=mask)
    tl.store(OrOut + offs, o, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        a = input1.contiguous()
        b = input2.contiguous()
        n = a.numel()
        out1 = torch.empty_like(a)
        out2 = torch.empty(a.shape, device=a.device, dtype=torch.bool)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _min_or_kernel[grid](a, b, out1, out2, n, BLOCK_SIZE=BLOCK_SIZE)
        return out1, out2
