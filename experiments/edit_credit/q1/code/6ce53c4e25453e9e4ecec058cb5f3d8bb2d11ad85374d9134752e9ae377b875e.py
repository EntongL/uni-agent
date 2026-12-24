import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(X, OUT, N, BLOCK_N: tl.constexpr):
    b = tl.program_id(0)
    base = X + b * N * N
    rows = tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_N)
    vals = tl.load(base + rows[:, None] * N + cols[None, :])
    result = tl.where(cols[None, :] <= rows[:, None], vals, 0.0)
    result = tl.where(result > 0, 1.0, tl.where(result < 0, -1.0, 0.0))
    tl.store(OUT + b * N * N + rows[:, None] * N + cols[None, :], result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        batch = x.shape[0]
        n = x.shape[-1]
        _tril_sign_kernel[(batch,)](x, out, n, BLOCK_N=n)
        return out
