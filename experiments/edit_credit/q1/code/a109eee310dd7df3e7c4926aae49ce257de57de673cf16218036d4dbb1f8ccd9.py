import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(X, Y, O1, O2, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    m = tl.minimum(x, y)
    o2 = (x > 0.5) | (y > 0.5)
    tl.store(O1 + offs, m, mask=mask)
    tl.store(O2 + offs, o2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        a = input1.contiguous()
        b = input2.contiguous()
        n = a.numel()
        out1 = torch.empty_like(a)
        out2 = torch.empty(n, dtype=torch.bool, device=a.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _min_or_kernel[grid](a, b, out1, out2, n, BLOCK_SIZE=BLOCK_SIZE)
        return out1, out2
