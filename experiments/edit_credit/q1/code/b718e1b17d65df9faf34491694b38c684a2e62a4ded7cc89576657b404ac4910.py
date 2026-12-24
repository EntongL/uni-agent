import torch
import triton
import triton.language as tl


@triton.jit
def _stack_expm1_rows_kernel(X, Y, B, N, BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_SIZE)
    mask = offs_n < N
    xb = tl.load(X + pid_b * N + offs_n, mask=mask)
    yb = tl.exp(xb) - 1.0
    tl.store(Y + pid_b * N + offs_n, yb, mask=mask)


def _next_pow2(n):
    return max(16, triton.next_power_of_2(n))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        rowout = torch.empty((B, N), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = _next_pow2(N)
        _stack_expm1_rows_kernel[(B,)](x, rowout, B, N, BLOCK_SIZE=BLOCK_SIZE)
        y = torch.stack([rowout[i] for i in range(B)])
        return y
