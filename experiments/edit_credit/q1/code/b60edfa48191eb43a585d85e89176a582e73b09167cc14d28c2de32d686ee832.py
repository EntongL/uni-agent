import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(X, T1, T2, OUT,
                    C, C1, C2,
                    DIVISOR,
                    SPATIAL,
                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = tl.cdiv(SPATIAL, BLOCK)
    idx = pid * n
    b = idx // C
    rem = idx - b * C
    ch = rem // n
    s0 = rem - ch * n
    s = s0 * BLOCK + tl.arange(0, BLOCK)
    mask = s < SPATIAL
    out_off = ((b * C + ch) * SPATIAL) + s
    omask = mask & (ch < C)
    if ch < C1:
        val = tl.load(X + (b * C1 + ch) * SPATIAL + s, mask=mask, other=0.0) / DIVISOR
    elif ch < C1 + C2:
        val = tl.load(T1 + (ch - C1) * SPATIAL + s, mask=mask, other=0.0)
    else:
        val = tl.load(T2 + (ch - C1 - C2) * SPATIAL + s, mask=mask, other=0.0)
    tl.store(OUT + out_off, val, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        b, c0, h, w = x.shape
        t1 = self.tensor1.contiguous()
        t2 = self.tensor2.contiguous()
        c1 = t1.shape[0]
        c2 = t2.shape[0]
        spatial = h * w
        C = c0 + c1 + c2
        out = torch.empty((b, C, h, w), device=x.device, dtype=x.dtype)
        if C == 0 or b == 0 or spatial == 0:
            return out
        BLOCK = 256
        grid = (b * C,)
        _div_cat_kernel[grid](x, t1, t2, out, C, c0, c1, self.divisor, spatial, BLOCK=BLOCK)
        return out
