import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(input1_ptr, input2_ptr, out1_ptr, out2_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total
    x = tl.load(input1_ptr + offsets, mask=mask)
    y = tl.load(input2_ptr + offsets, mask=mask)
    mn = tl.minimum(x, y)
    lor = tl.logical_or(x > 0.5, y > 0.5)
    tl.store(out1_ptr + offsets, mn, mask=mask)
    tl.store(out2_ptr + offsets, lor, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        x = input1.contiguous()
        y = input2.contiguous()
        out1 = torch.empty_like(x)
        out2 = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        total = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _min_or_kernel[grid](x, y, out1, out2, total, BLOCK_SIZE=BLOCK_SIZE)
        return out1, out2
