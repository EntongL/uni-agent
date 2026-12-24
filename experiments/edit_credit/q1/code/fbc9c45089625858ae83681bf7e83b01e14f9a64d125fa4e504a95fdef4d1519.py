import torch
import triton
import triton.language as tl


@triton.jit
def _minimum_or_kernel(x_ptr, y_ptr, min_out_ptr, or_out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    mn = tl.minimum(x, y)
    orv = (x > 0.5) | (y > 0.5)
    tl.store(min_out_ptr + offsets, mn, mask=mask)
    tl.store(or_out_ptr + offsets, orv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, input1, input2):
        input1 = input1.contiguous()
        input2 = input2.contiguous()
        shape = input1.shape
        n_elements = input1.numel()

        output1 = torch.empty_like(input1)
        output2 = torch.empty(shape, device=input1.device, dtype=torch.bool)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _minimum_or_kernel[grid](input1, input2, output1, output2, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        return output1, output2
