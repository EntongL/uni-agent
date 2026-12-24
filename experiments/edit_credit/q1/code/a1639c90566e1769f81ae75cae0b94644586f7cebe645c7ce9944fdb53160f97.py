import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_sigmoid_kernel(
    X, Y, OUT,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    k = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    i = k // M
    j = k % M

    x_val = tl.load(X + i)
    y_val = tl.load(Y + j)

    out0 = 1.0 / (1.0 + tl.exp(-x_val))
    out1 = 1.0 / (1.0 + tl.exp(-y_val))

    o0 = OUT + k
    tl.store(o0, out0)
    tl.store(o0 + 1, out1)


class ModelNew(torch.nn.Module):
    def __init__(self, in_size, out_size):
        super(ModelNew, self).__init__()
        self.in_size = in_size
        self.out_size = out_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.numel()
        M = y.numel()
        out = torch.empty((N * M, 2), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 128
        total = N * M
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _meshgrid_stack_sigmoid_kernel[grid](x, y, out, M, BLOCK_SIZE=BLOCK_SIZE)
        return out
