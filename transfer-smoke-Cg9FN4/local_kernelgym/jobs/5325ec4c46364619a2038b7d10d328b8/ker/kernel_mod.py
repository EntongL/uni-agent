import torch
import triton
import triton.language as tl


@triton.jit
def kernel(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    value = tl.load(x_ptr + row * N + offs, mask=mask, other=0)
    tl.store(y_ptr + row * N + offs, value, mask=mask)


class ModelNew(torch.nn.Module):
    def forward(self, x):
        m, n = x.shape
        y = torch.empty_like(x)
        kernel[(m,)](x, y, n, BLOCK=1024)
        return y
