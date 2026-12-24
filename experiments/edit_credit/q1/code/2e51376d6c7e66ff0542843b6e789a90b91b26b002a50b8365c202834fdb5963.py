import torch
import triton
import triton.language as tl


@triton.jit
def _sign_val(x):
    return tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))


@triton.jit
def _tril_sign_kernel(X, OUT, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0)
    sign = _sign_val(x)
    result = tl.where(cols <= row, sign, 0.0)
    tl.store(OUT + row * N + cols, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[-1]
        rows = x.shape[0]
        BLOCK = 16
        grid = (rows, (n + BLOCK - 1) // BLOCK)
        _tril_sign_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
