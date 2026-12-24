import torch
import triton
import triton.language as tl


@triton.jit
def _detach_where_kernel(X, COND, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    c = tl.load(COND + offs, mask=mask)
    result = tl.where(c, x, x * 0.5)
    tl.store(OUT + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, condition):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.condition = condition

    def forward(self, x, condition):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _detach_where_kernel[grid](x, condition, out, n, BLOCK=BLOCK)
        return out
