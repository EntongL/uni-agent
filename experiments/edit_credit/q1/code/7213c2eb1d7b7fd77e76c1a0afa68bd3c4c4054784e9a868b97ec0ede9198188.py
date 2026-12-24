import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(X, OUT, total, NN: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    mask = idx < total
    vals = tl.load(X + idx, mask=mask, other=0)
    row = (idx % (NN * NN)) // NN
    col = idx % NN
    sign_val = tl.where(vals > 0, 1, tl.where(vals < 0, -1, 0))
    result = tl.where(row >= col, sign_val, 0)
    tl.store(OUT + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        batch = x.shape[0]
        n = x.shape[1]
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = max(64, total)
        BLOCK = 1 << (BLOCK - 1).bit_length()
        _tril_sign_kernel[(1,)](x, out, total, NN=n, BLOCK=BLOCK)
        return out
