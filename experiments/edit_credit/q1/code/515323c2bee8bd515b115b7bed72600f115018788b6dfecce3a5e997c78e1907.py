import torch
import triton
import triton.language as tl


@triton.jit
def _where_kernel(x_ptr, cond_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    c = tl.load(cond_ptr + offs, mask=mask)
    result = tl.where(c, x, x * 0.5)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, condition):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.condition = condition

    def forward(self, x, condition):
        x = torch.detach(x)
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 128
        grid = ((n + BLOCK - 1) // BLOCK,)
        _where_kernel[grid](x, condition, out, n, BLOCK=BLOCK)
        return out
