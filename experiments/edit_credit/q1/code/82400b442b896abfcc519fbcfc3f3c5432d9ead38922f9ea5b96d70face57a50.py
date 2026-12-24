import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(A, B, OUT_MIN, OUT_OR, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    a = tl.load(A + offsets, mask=mask)
    b = tl.load(B + offsets, mask=mask)
    mn = tl.minimum(a, b)
    o1 = (a > 0.5)
    o2 = (b > 0.5)
    lor = tl.logical_or(o1, o2)
    tl.store(OUT_MIN + offsets, mn, mask=mask)
    tl.store(OUT_OR + offsets, lor, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        out_min = torch.empty_like(input1)
        out_or = torch.empty(input1.shape, dtype=torch.bool, device=input1.device)
        n_elements = input1.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_or_kernel[grid](input1, input2, out_min, out_or, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out_min, out_or
