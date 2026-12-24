import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(X, OUT, NN: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    cols = tl.arange(0, BLOCK)
    mask = (rows < NN) & (cols < NN)
    base = pid * NN * NN
    ptrs = X + base + rows[:, None] * NN + cols[None, :]
    vals = tl.load(ptrs, mask=mask, other=0)
    sign_val = tl.where(vals > 0, 1, tl.where(vals < 0, -1, 0))
    result = tl.where(rows[:, None] >= cols[None, :], sign_val, 0)
    out_ptrs = OUT + base + rows[:, None] * NN + cols[None, :]
    tl.store(out_ptrs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        batch = x.shape[0]
        n = x.shape[1]
        out = torch.empty_like(x)
        BLOCK = max(16, n)
        BLOCK = 1 << (BLOCK - 1).bit_length()
        _tril_sign_kernel[(batch,)](x, out, NN=n, BLOCK=BLOCK)
        return out
