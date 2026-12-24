import torch
import triton
import triton.language as tl


@triton.jit
def _where_kernel(X, C, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    c = tl.load(C + offs, mask=mask)
    y = tl.where(c, x, x * 0.5)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, condition):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.condition = condition

    def forward(self, x, condition):
        x = x.detach()
        x = x.contiguous()
        condition = condition.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        if n == 0:
            return out
        x_flat = x.view(-1)
        c_flat = condition.view(-1)
        out_flat = out.view(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _where_kernel[grid](x_flat, c_flat, out_flat, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
