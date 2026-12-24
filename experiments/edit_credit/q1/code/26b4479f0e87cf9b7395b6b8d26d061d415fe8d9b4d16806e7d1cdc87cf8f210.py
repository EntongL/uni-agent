import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(x_ptr, y_ptr, out_min_ptr, out_or_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    mn = tl.minimum(x, y)
    orv = (x > 0.5) | (y > 0.5)

    tl.store(out_min_ptr + offsets, mn, mask=mask)
    tl.store(out_or_ptr + offsets, orv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        input1 = input1.contiguous()
        input2 = input2.contiguous()

        out1 = torch.empty_like(input1)
        out2 = torch.empty(input1.shape, device=input1.device, dtype=torch.bool)

        n_elements = input1.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        _min_or_kernel[grid](input1, input2, out1, out2, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        return out1, out2
