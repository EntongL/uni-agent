import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(A, B, O1, O2, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(A + offs, mask=mask)
    b = tl.load(B + offs, mask=mask)
    mn = tl.minimum(a, b)
    lor = tl.logical_or(a > 0.5, b > 0.5)
    tl.store(O1 + offs, mn, mask=mask)
    tl.store(O2 + offs, lor, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        shape = input1.shape
        n_elements = input1.numel()
        out1 = torch.empty_like(input1)
        out2 = torch.empty(shape, dtype=torch.bool, device=input1.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_or_kernel[grid](input1, input2, out1, out2, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out1, out2
