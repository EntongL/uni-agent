import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(X, Out, B, N, M, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // N
    i = pid % N

    base = (b * N + i) * M
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    x = tl.load(X + base + offs_m, mask=mask_m)
    sign = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    out = tl.where(offs_m <= i, sign, 0.0)
    tl.store(Out + base + offs_m, out, mask=mask_m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        B, N, M = x.shape
        out = torch.empty_like(x)
        BLOCK_M = triton.next_power_of_2(M)
        _tril_sign_kernel[(B * N,)](x, out, B, N, M, BLOCK_M=BLOCK_M)
        return out
