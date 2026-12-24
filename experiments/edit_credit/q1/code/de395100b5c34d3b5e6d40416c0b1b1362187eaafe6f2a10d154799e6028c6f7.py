import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(a_ptr, b_ptr, min_out_ptr, or_out_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    mn = tl.minimum(a, b)
    lor = (a > 0.5) | (b > 0.5)
    tl.store(min_out_ptr + offs, mn, mask=mask)
    tl.store(or_out_ptr + offs, lor, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        shape = input1.shape
        total = input1.numel()
        a = input1.reshape(-1)
        b = input2.reshape(-1)
        out_min = torch.empty_like(a)
        out_or = torch.empty(total, device=input1.device, dtype=torch.bool)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _min_or_kernel[grid](a, b, out_min, out_or, total, BLOCK_SIZE=BLOCK_SIZE)

        return out_min.reshape(shape), out_or.reshape(shape)
