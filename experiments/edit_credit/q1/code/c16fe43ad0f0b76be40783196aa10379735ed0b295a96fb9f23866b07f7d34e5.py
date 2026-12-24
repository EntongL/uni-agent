import torch
import triton
import triton.language as tl


@triton.jit
def _dist_kernel(X, Y, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.load(Y + offs, mask=mask, other=0.0)
    d = x - y
    acc = tl.sum(d * d)
    dist = tl.sqrt(acc)
    if pid == 0:
        tl.store(OUT, dist)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        device = x.device
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        out = torch.empty((), dtype=x.dtype, device=device)
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _dist_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        # torch.sinc(x) = sin(pi*x)/(pi*x)
        pi = 3.141592653589793
        result = torch.sin(pi * out) / (pi * out)
        return result
