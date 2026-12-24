import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    offs = col * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + row * N + offs, mask=mask)
    result = tl.exp(vals) - 1
    tl.store(out_ptr + row * N + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK = 16
        grid = (M, (N + BLOCK - 1) // BLOCK)
        _expm1_kernel[grid](x, out, M, N, BLOCK=BLOCK)
        return out
