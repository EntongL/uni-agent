import torch
import triton
import triton.language as tl


@triton.jit
def _max_copy_kernel(X, Y, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    z = tl.maximum(x, y)
    tl.store(OUT + offs, z, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = triton.next_power_of_2(n)
        grid = (1,)
        _max_copy_kernel[grid](x, y, out, n, BLOCK=BLOCK)
        return out
