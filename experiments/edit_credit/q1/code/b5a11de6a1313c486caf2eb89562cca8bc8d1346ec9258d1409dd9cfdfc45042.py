import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_amax_kernel(x_ptr, out_ptr, C, HW, BLOCK_HW: tl.constexpr):
    # x: [B, C, H, W]; C is even. GLU splits channels in half -> [B, C/2, H, W].
    # out = amax(glu, dim=1) -> [B, H, W]; out[b, hw] = max over c in [0, C/2)
    #       of x[b, c, hw] * sigmoid(x[b, c + C/2, hw])
    b = tl.program_id(0)
    hw0 = tl.program_id(1)
    half = C // 2
    hw = hw0 * BLOCK_HW + tl.arange(0, BLOCK_HW)
    hmask = hw < HW
    acc = tl.full([BLOCK_HW], float('-inf'), dtype=tl.float32)
    for c in range(0, half):
        a = tl.load(x_ptr + (b * C + c) * HW + hw, mask=hmask, other=0.0)
        g = tl.load(x_ptr + (b * C + c + half) * HW + hw, mask=hmask, other=0.0)
        y = a * tl.sigmoid(g)
        acc = tl.maximum(acc, y)
    tl.store(out_ptr + b * HW + hw, acc, mask=hmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty(B, H, W, dtype=x.dtype, device=x.device)
        BLOCK_HW = 1024
        grid = (B, triton.cdiv(HW, BLOCK_HW))
        _glu_amax_kernel[grid](x, out, C, HW, BLOCK_HW=BLOCK_HW)
        return out
