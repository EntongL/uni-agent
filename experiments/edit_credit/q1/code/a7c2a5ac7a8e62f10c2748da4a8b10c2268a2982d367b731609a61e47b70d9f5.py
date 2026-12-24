import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(a_ptr, b_ptr, o1_ptr, o2_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    out1 = tl.minimum(a, b)
    out2 = tl.logical_or(a > 0.5, b > 0.5)
    tl.store(o1_ptr + offs, out1, mask=mask)
    tl.store(o2_ptr + offs, out2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        shape = input1.shape
        n_elements = input1.numel()
        out1 = torch.empty_like(input1)
        out2 = torch.empty(input1.shape, dtype=torch.bool, device=input1.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_or_kernel[grid](input1, input2, out1, out2, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out1, out2
