import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(X1, X2, O1, O2, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x1 = tl.load(X1 + offsets, mask=mask)
    x2 = tl.load(X2 + offsets, mask=mask)

    m = tl.minimum(x1, x2)
    tl.store(O1 + offsets, m, mask=mask)

    b = (x1 > 0.5) | (x2 > 0.5)
    tl.store(O2 + offsets, b, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        input1 = input1.contiguous()
        input2 = input2.contiguous()
        out1 = torch.empty_like(input1)
        out2 = torch.empty(input1.shape, device=input1.device, dtype=torch.bool)

        n_elements = input1.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        _min_or_kernel[grid](input1, input2, out1, out2, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out1, out2
