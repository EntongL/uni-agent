import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(input1_ptr, input2_ptr, out1_ptr, out2_ptr,
                    n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(input1_ptr + offs, mask=mask)
    b = tl.load(input2_ptr + offs, mask=mask)
    mn = tl.minimum(a, b)
    orv = (a > 0.5) | (b > 0.5)
    tl.store(out1_ptr + offs, mn, mask=mask)
    tl.store(out2_ptr + offs, orv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        out1 = torch.empty_like(input1)
        out2 = torch.empty(input1.shape, dtype=torch.bool, device=input1.device)
        n_elements = input1.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_or_kernel[grid](input1, input2, out1, out2, n_elements,
                             BLOCK_SIZE=BLOCK_SIZE)
        return out1, out2
