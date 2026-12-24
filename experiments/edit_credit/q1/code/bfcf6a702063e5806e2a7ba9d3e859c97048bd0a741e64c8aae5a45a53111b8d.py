import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_rows_kernel(X, OUT, R, CHUNK, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    total = R * CHUNK
    c = total // CHUNK
    base = X + row * total + chunk * c
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for _ in range(c):
        offs = tl.arange(0, BLOCK_SIZE)
        x = tl.load(base + offs)
        acc += tl.where(x != x, 0.0, x)
        base += BLOCK_SIZE
    tl.store(OUT + row, tl.sum(acc, axis=0))


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = tuple(new_shape)

    def forward(self, x):
        total = x.numel()
        new_shape = self.new_shape
        B = new_shape[0]
        R = total // B
        out = torch.empty(B, dtype=x.dtype, device=x.device)
        cands = [c for c in range(8, 0, -1) if R % c == 0]
        if cands:
            CHUNK = cands[0]
        else:
            CHUNK = 1
        _nansum_rows_kernel[(B, CHUNK)](x, out, R, CHUNK, BLOCK_SIZE=256)
        return out
