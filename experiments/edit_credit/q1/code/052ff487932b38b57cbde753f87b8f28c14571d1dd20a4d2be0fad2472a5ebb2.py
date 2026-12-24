import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(X, OUT, S, BLOCK: tl.constexpr):
    # Each program handles one matrix of size S x S.
    # S is the matrix dimension. Total batch = X.numel() / (S*S).
    m = tl.program_id(0)
    base = m * S * S
    rows = tl.arange(0, BLOCK)
    cols = tl.arange(0, BLOCK)
    vals = tl.load(X + base + rows[:, None] * S + cols[None, :], mask=(rows[:, None] < S) & (cols[None, :] < S), other=0.0)
    result = tl.where(rows[:, None] >= cols[None, :], vals, 0.0)
    result = tl.sign(result)
    tl.store(OUT + base + rows[:, None] * S + cols[None, :], result, mask=(rows[:, None] < S) & (cols[None, :] < S))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        batch = x.shape[0]
        BLOCK = self.input_size
        grid = (batch,)
        _tril_sign_kernel[grid](x, out, self.input_size, BLOCK=BLOCK)
        return out
