import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(X, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one 2D tile of size BLOCK x BLOCK
    # X is [batch, N, N], we process one batch element per program
    # but input is small (8x8), so just handle the whole thing
    # X shape: [batch, N, N]
    batch = X.shape[0]
    # each program handles one batch element
    b = pid
    for i in range(0, N, BLOCK):
        for j in range(0, N, BLOCK):
            rows = i + tl.arange(0, BLOCK)
            cols = j + tl.arange(0, BLOCK)
            mask = (rows < N) & (cols < N)
            vals = tl.load(X + b * N * N + rows * N + cols, mask=mask, other=0)
            result = tl.where(rows >= cols, tl.sign(vals), 0)
            tl.store(OUT + b * N * N + rows * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x_shape = x.shape
        batch = x_shape[0]
        n = x_shape[1]
        out = torch.empty_like(x)
        BLOCK = max(16, triton.next_power_of_2(n))
        _tril_sign_kernel[(batch,)](x, out, n, BLOCK=BLOCK)
        return out
