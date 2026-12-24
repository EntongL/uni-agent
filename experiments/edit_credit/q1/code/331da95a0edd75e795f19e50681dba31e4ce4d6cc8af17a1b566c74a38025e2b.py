import torch
import triton
import triton.language as tl


@triton.jit
def _where_detach_kernel(x_ptr, cond_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask)
    c = tl.load(cond_ptr + offsets, mask=mask)
    res = tl.where(c, x, x * 0.5)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, condition):
        super().__init__()
        self.input_size = input_size
        self.condition = condition

    def forward(self, x, condition):
        x = x.detach()
        x = x.contiguous()
        condition = condition.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _where_detach_kernel[grid](x, condition, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
