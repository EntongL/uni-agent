import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_idx_kernel(X, OUT, INW, HALF, IDX_N, BLK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLK)
    m = cols < IDX_N
    xv = tl.load(X + row * INW + cols, mask=m, other=0.0)
    gv = tl.load(X + row * INW + HALF + cols, mask=m, other=0.0)
    res = xv * tl.sigmoid(gv)
    tl.store(OUT + row * IDX_N + cols, res, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.half = input_size // 2
        self.index_size = index_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], self.index_size, device=x.device, dtype=x.dtype)
        _glu_idx_kernel[(x.shape[0],)](x, out, self.input_size, self.half, self.index_size, BLK=128)
        return out
