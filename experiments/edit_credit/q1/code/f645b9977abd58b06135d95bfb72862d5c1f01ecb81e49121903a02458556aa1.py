import torch
import triton
import triton.language as tl


@triton.jit
def _relu_eq_kernel(X, Y, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)
    xr = tl.maximum(x, tl.zeros_like(x))
    eq = (xr == y)
    tl.store(Out + offsets, eq, mask=mask)


def _launch_relu_eq(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
    n_elements = x.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _relu_eq_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        return _launch_relu_eq(x, y)
