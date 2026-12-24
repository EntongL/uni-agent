import torch
import triton
import triton.language as tl


@triton.jit
def _relu_eq_kernel(X, Y, Out, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    x_relu = tl.maximum(x, tl.zeros_like(x))
    res = (x_relu == y).to(Out.dtype.element_ty)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _relu_eq_kernel[grid](x, y, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
