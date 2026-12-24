import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT, C, HW, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    pid_c = tl.program_id(0)
    row = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    col = tl.arange(0, BLOCK_HW)
    HW_C = HW * C
    base = (row * HW + col[None, :]) * C
    mask = col[None, :] < HW_C
    x = tl.load(X + base, mask=mask, other=float("-inf"))
    m = tl.max(x, axis=0)
    m = tl.maximum(m, 1e-30)
    r = tl.log2(m)
    optr = OUT + row * HW_C + col[None, :]
    tl.store(optr, r[None, :], mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        HW = H * W
        BLOCK_C = 64
        BLOCK_HW = 1024
        grid = (triton.cdiv(C, BLOCK_C),)
        _max_log2_kernel[grid](x, out, C, HW, BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
