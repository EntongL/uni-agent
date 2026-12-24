import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(X, Y, OMIN, OOR, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    mn = tl.minimum(x, y)
    oor = (x > 0.5) | (y > 0.5)
    tl.store(OMIN + offs, mn, mask=mask)
    tl.store(OOR + offs, oor, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        input1 = input1.contiguous()
        input2 = input2.contiguous()
        shape = input1.shape
        n_elements = input1.numel()
        output1 = torch.empty(shape, dtype=input1.dtype, device=input1.device)
        output2 = torch.empty(shape, dtype=torch.bool, device=input1.device)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_or_kernel[grid](input1, input2, output1, output2, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return output1, output2
