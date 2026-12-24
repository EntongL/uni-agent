import torch
import triton
import triton.language as tl


@triton.jit
def _where_half_kernel(x_ptr, cond_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    c = tl.load(cond_ptr + offs, mask=mask)
    out = tl.where(c, x, x * 0.5)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, condition):
        super().__init__()
        self.input_size = input_size
        self.condition = condition

    def forward(self, x, condition):
        x = x.detach()
        out = torch.empty_like(x)
        N = x.numel()
        x = x.reshape(-1)
        cond = condition.reshape(-1)
        out = out.reshape(-1)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _where_half_kernel[grid](x, cond, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x.shape)
