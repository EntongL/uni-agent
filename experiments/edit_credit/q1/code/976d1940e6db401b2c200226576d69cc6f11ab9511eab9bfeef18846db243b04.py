import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_stack_kernel(X, Y,
                        C,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < C
    xval = tl.load(X + offs, mask=mask)
    out = tl.exp(xval) - 1.0
    tl.store(Y + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x):
        xf = x.reshape(-1)
        C = xf.numel()
        out = torch.empty_like(xf)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(C, BLOCK_SIZE),)
        _expm1_stack_kernel[grid](xf, out, C, BLOCK_SIZE=BLOCK_SIZE)
        return out
