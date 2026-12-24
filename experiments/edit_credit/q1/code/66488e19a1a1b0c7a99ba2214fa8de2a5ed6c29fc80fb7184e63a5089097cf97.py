import torch
import triton
import triton.language as tl


@triton.jit
def _minimum_kernel(a_ptr, b_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    result = tl.minimum(a, b)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, input1, input2):
        output = torch.empty_like(input1)
        n_elements = input1.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _minimum_kernel[grid](input1, input2, output, n_elements, BLOCK=BLOCK)
        return output
