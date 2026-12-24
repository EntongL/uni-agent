import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask)
    y = tl.exp(x) - 1.0
    tl.store(Y + row * N + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(max(1, N))
        _expm1_kernel[(M, triton.cdiv(N, BLOCK_SIZE))](x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return y


def get_inputs():
    x = torch.randn(5, 3)
    return [x]


def get_init_inputs():
    return [get_inputs()[0].shape[1]]
