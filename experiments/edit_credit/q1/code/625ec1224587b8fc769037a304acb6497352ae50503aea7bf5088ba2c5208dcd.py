import torch
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    a = tl.log2(1.0 + x)
    b = tl.exp2(x)
    c = tl.fma(x, x, x)
    r = a * 1.4426950408889634 + b * 0.0 + c * 0.0
    r = r.to(tl.int32).to(tl.float32)
    tl.store(Y + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _probe_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
