import torch
import triton
import triton.language as tl


@triton.jit
def _log2_add_kernel(X, Y, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)
    res = tl.log2(x) + y
    tl.store(Out + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x3 = x.contiguous()
        y3 = y.contiguous()
        out3 = out.view(-1)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_add_kernel[grid](x3, y3, out3, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.view_as(x)
