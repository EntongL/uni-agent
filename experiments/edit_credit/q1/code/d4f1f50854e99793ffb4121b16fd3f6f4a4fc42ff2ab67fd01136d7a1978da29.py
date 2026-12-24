import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(X, Out, B, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // N
    i = pid % N

    offs = tl.arange(0, BLOCK_SIZE)
    base = (b * N + i) * N
    mask = offs < N
    ptr = X + base + offs
    x = tl.load(ptr, mask=mask)
    below = i <= offs
    sign = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    out = tl.where(below, sign, 0.0)
    tl.store(Out + base + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        B, N, M = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(M)
        _tril_sign_kernel[(B * N,)](x, out, B, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
