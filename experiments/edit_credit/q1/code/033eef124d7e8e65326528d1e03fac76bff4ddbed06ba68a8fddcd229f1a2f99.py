import torch
import torch.nn as nn
import triton
import triton.language as tl


def _npg_for_rows(rows, cols):
    r = (rows + 1) >> 1
    return max(1, min(256, (r * cols) // 256))


@triton.jit
def _isin_any_kernel(xp, elp, o16, R, COLS, M, NPG: tl.constexpr):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    col0 = pid1 * 256
    m = M + (M >> 1) + 1
    if pid0 == 0:
        acc16 = tl.zeros((), dtype=tl.float16)
        for i in tl.range(0, R, 2, num_stages=1):
            base = i * COLS
            a = tl.load(xp + base + col0 + tl.arange(0, 256))
            b = tl.load(xp + base + 256 + col0 + tl.arange(0, 256))
            for j in tl.range(0, m, num_stages=1):
                e16 = tl.load(elp + j).to(tl.float16)
                ea = e16.to(tl.float32)
                eb = e16.to(tl.float32)
                acc16 += tl.where((a == ea) | (b == eb), 1.0, 0.0)
            if acc16 != 0.0:
                break
        tl.store(o16, acc16)
    else:
        s16 = tl.zeros((), dtype=tl.float16)
        r0 = pid0
        r0 = tl.where(r0 >= R, R - 1, r0)
        for i in tl.range(r0, R, NPG, num_stages=1):
            base = i * COLS
            a = tl.load(xp + base + col0 + tl.arange(0, 256))
            b = tl.load(xp + base + 256 + col0 + tl.arange(0, 256))
            for j in tl.range(0, m, num_stages=1):
                e16 = tl.load(elp + j).to(tl.float16)
                ea = e16.to(tl.float32)
                eb = e16.to(tl.float32)
                s16 += tl.where((a == ea) | (b == eb), 1.0, 0.0)
            if s16 != 0.0:
                break
        tl.store(o16 + pid0, s16)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        x = x.contiguous()
        elements = elements.contiguous()
        R = int(x.shape[0])
        COLS = int(x.shape[1])
        NPG = _npg_for_rows(R, COLS)
        out16 = torch.empty((NPG,), dtype=torch.float16, device=x.device)
        _isin_any_kernel[(1, 2, NPG)](x, elements, out16, R, COLS, 128, NPG, num_warps=4)
        return (out16.view(-1, 1) != torch.zeros((NPG, 1), dtype=torch.float16, device=x.device)).any(dim=0)
