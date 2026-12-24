import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(A, B, OutMin, OutOr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(A + offs, mask=mask)
    b = tl.load(B + offs, mask=mask)
    mn = tl.minimum(a, b)
    o = (a > 0.5) | (b > 0.5)
    tl.store(OutMin + offs, mn, mask=mask)
    tl.store(OutOr + offs, o, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, input1, input2):
        input1 = input1.contiguous()
        input2 = input2.contiguous()
        shape = input1.shape
        out1 = torch.empty(shape, dtype=input1.dtype, device=input1.device)
        out2 = torch.empty(shape, dtype=torch.bool, device=input1.device)
        n = out1.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _min_or_kernel[grid](input1, input2, out1, out2, n, BLOCK_SIZE=BLOCK_SIZE)
        return out1, out2
