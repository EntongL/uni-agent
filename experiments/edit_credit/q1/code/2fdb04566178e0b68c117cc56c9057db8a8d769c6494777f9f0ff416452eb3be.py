import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(X, Y, L, HALF_L, BLOCK: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_j = tl.program_id(1)
    offs = pid_j * BLOCK + tl.arange(0, BLOCK)
    for c in tl.range(0, HALF_L, BLOCK):
        j = c + offs
        mask = j < HALF_L
        x0 = tl.load(X + pid_b * L + 2 * j, mask=mask).to(tl.float32)
        x1 = tl.load(X + pid_b * L + 2 * j + 1, mask=mask).to(tl.float32)
        m0 = x0 * tl.sigmoid(x0)
        m1 = x1 * tl.sigmoid(x1)
        a = (m0 + m1) * 0.25
        tl.store(Y + pid_b * HALF_L + j, a.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, L = x.shape
        HALF_L = L // 2
        out = torch.empty((B, HALF_L), dtype=x.dtype, device=x.device)
        BLOCK = 256
        grid = (B, triton.cdiv(HALF_L, BLOCK))
        _mish_avgpool1d_kernel[grid](x, out, L, HALF_L, BLOCK=BLOCK)
        return out
