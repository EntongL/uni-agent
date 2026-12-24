import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_amax_kernel(x_ptr, out_ptr, C, H, W2, BLOCK_W: tl.constexpr):
    # x: [B, C, H, W]; GLU default dim=-1 splits last dim W in half -> W2 = W//2.
    # glu[b, c, h, w] = x[b, c, h, w] * sigmoid(x[b, c, h, w + W2])
    # out = amax(glu, dim=1) -> [B, H, W2]; out[b, h, w] = max over c of glu[b, c, h, w]
    b = tl.program_id(0)
    h = tl.program_id(1)
    w0 = tl.program_id(2)
    w = w0 * BLOCK_W + tl.arange(0, BLOCK_W)
    wmask = w < W2
    acc = tl.full([BLOCK_W], float('-inf'), dtype=tl.float32)
    for c in range(0, C):
        base = ((b * C + c) * H + h) * (2 * W2)
        a = tl.load(x_ptr + base + w, mask=wmask, other=0.0)
        g = tl.load(x_ptr + base + w + W2, mask=wmask, other=0.0)
        y = a * tl.sigmoid(g)
        acc = tl.maximum(acc, y)
    tl.store(out_ptr + (b * H + h) * W2 + w, acc, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        W2 = W // 2
        out = torch.empty(B, H, W2, dtype=x.dtype, device=x.device)
        BLOCK_W = 128
        grid = (B, H, triton.cdiv(W2, BLOCK_W))
        _glu_amax_kernel[grid](x, out, C, H, W2, BLOCK_W=BLOCK_W)
        return out
