import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(X, OUT, total, NN: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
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
        BLOCK = 128
        grid = ((total + BLOCK - 1) // BLOCK,)
        _tril_sign_kernel[grid](x, out, total, NN=n, BLOCK=BLOCK)
        return out
