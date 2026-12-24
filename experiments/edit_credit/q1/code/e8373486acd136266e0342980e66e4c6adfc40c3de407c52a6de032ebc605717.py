import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(X, Y,
                      L, D2,
                      HALF,
                      BLOCK: tl.constexpr):
    # X: (L, D)  where D = 2 * HALF
    # Y: (L, HALF)
    row = tl.program_id(0)
    if row >= L:
        return
    base = row * D2
    offs = tl.arange(0, BLOCK)
    mask = offs < HALF

    a = tl.load(X + base + offs, mask=mask)
    b = tl.load(X + base + HALF + offs, mask=mask)

    a = tl.maximum(tl.minimum(a, 6.0), 0.0)
    b = tl.maximum(tl.minimum(b, 6.0), 0.0)

    sig = tl.sigmoid(b)
    out = a * sig

    tl.store(Y + row * HALF + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        L, D = x.shape
        HALF = D // 2
        y = torch.empty((L, HALF), dtype=x.dtype, device=x.device)

        BLOCK = triton.next_power_of_2(HALF)
        grid = (L,)
        _relu6_glu_kernel[grid](x, y, L, D, HALF, BLOCK=BLOCK)
        return y
