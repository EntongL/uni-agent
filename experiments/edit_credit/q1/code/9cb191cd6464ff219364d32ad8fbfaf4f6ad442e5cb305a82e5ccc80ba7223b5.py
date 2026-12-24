import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_any_k1(xp, ep, op, ROWS, COLS, M):
    r0 = tl.program_id(0)
    c0 = tl.program_id(1)
    row = r0
    row = tl.where(row >= ROWS, ROWS - 1, row)
    b = row * COLS + c0 * 256
    x1 = tl.load(xp + b + tl.arange(0, 256))
    x2 = tl.load(xp + b + 256 + tl.arange(0, 256))
    acc = tl.zeros((), dtype=tl.int32)
    for j in tl.range(0, M):
        e = tl.load(ep + j)
        acc += tl.where((x1 == e) | (x2 == e), 1, 0)
    tl.store(op + r0, acc)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        x = x.contiguous()
        elements = elements.contiguous()
        R = int(x.shape[0])
        C = int(x.shape[1])
        M = int(elements.shape[0])
        out = torch.zeros((R,), dtype=torch.int32, device=x.device)
        _isin_any_k1[(R, 2)](x, elements, out, R, C, M, num_warps=4)
        return (out != 0).any()
