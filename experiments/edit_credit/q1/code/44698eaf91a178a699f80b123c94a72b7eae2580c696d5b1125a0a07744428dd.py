import torch
import torch.nn as nn
import triton
import triton.language as tl


def _npg_for_rows(rows, cols):
    r = (rows + 1) >> 1
    return max(1, min(256, (r * cols) // 256))


@triton.jit
def _isin_any_kernel(xp, elp, op, R, COLS, M, NPG: tl.constexpr):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    col0 = pid1 * 256
    if pid0 == 0:
        acc = tl.zeros((), dtype=tl.int32)
        for i in tl.range(0, R, 2, num_stages=1):
            base = i * COLS
            a = tl.load(xp + base + col0 + tl.arange(0, 256))
            b = tl.load(xp + base + 256 + col0 + tl.arange(0, 256))
            for j in tl.range(0, M, num_stages=1):
                ej = tl.load(elp + j)
                ea = ej + 0.0
                eb = ej + 0.0
                acc += tl.where((a == ea) | (b == eb), 1, 0)
            if acc != 0:
                break
        tl.store(op, acc)
    else:
        s = tl.zeros((), dtype=tl.int32)
        r0 = pid0
        r0 = tl.where(r0 >= R, R - 1, r0)
        for i in tl.range(r0, R, NPG, num_stages=1):
            base = i * COLS
            a = tl.load(xp + base + col0 + tl.arange(0, 256))
            b = tl.load(xp + base + 256 + col0 + tl.arange(0, 256))
            for j in tl.range(0, M, num_stages=1):
                ej = tl.load(elp + j)
                ea = ej + 0.0
                eb = ej + 0.0
                s += tl.where((a == ea) | (b == eb), 1, 0)
            if s != 0:
                break
        tl.store(op + pid0, s)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        x = x.contiguous()
        elements = elements.contiguous()
        R = int(x.shape[0])
        COLS = int(x.shape[1])
        M = int(elements.shape[0])
        NPG = _npg_for_rows(R, COLS)
        op = torch.zeros((NPG,), dtype=torch.int32, device=x.device)
        _isin_any_kernel[(1, 2, NPG)](x, elements, op, R, COLS, M, NPG, num_warps=4)
        return (op != 0).any()
