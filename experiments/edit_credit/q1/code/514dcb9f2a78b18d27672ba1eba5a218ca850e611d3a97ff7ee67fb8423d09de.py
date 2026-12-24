import torch
import triton
import triton.language as tl


@triton.jit
def _detach_where_kernel(x_ptr, cond_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    c = tl.load(cond_ptr + offs, mask=mask)
    y = tl.where(c, x, x * 0.5)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, condition):
        super().__init__()
        self.input_size = input_size
        self.condition = condition

    def forward(self, x, condition):
        x = torch.detach(x)
        out = torch.empty_like(x)
        N = x.numel()
        if N > 0:
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(N, BLOCK_SIZE),)
            _detach_where_kernel[grid](x, condition, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
