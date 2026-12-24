import torch
import triton
import triton.language as tl


@triton.jit
def _affine_vec_kernel(x_ptr, a, b, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = (x - a) * b
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        N = x.numel()
        y = torch.empty_like(x)
        a_val = self.a.item()
        b_val = self.b.item()
        BLOCK_SIZE = 256
        grid = (triton.next_power_of_2(N),)
        _affine_vec_kernel[grid](x, a_val, b_val, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
