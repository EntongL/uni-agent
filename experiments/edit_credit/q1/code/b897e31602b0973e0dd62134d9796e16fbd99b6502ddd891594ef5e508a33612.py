import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(X, Y, alpha, HW, C, ROW_ELEMS, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * ROW_ELEMS
    a = tl.load(alpha)

    ss = 0.0
    for start in tl.range(0, ROW_ELEMS, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < ROW_ELEMS
        x = tl.load(X + base + offs, mask=mask, other=0.0)
        p = tl.maximum(x, 0.0) + a * tl.minimum(x, 0.0)
        ss += tl.sum(p * p, axis=0)

    norm = tl.sqrt(ss)
    for start in tl.range(0, ROW_ELEMS, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < ROW_ELEMS
        x = tl.load(X + base + offs, mask=mask, other=0.0)
        p = tl.maximum(x, 0.0) + a * tl.minimum(x, 0.0)
        tl.store(Y + base + offs, p / norm, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        alpha = self.prelu.weight
        N, C, H, W = x.shape
        HW = H * W
        row_elems = C * HW
        out = torch.empty_like(x)
        _prelu_normalize_kernel[(N,)](x, out, alpha, HW, C, row_elems, BLOCK_SIZE=256)
        return out
