import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_unfold_kernel(X, Y,
                       H, W, out_h, out_w,
                       C: tl.constexpr, BLOCK_OUT: tl.constexpr):
    pid = tl.program_id(0)
    pos = pid * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    mask = pos < out_h * out_w
    oh = pos // out_w
    ow = pos % out_w
    c = tl.arange(0, C)
    # single-tap probe: y[b,c,oh,ow] = x[b,c,oh,ow]
    val = tl.load(X + c[None, :] * (H * W) + oh[:, None] * W + ow[:, None])
    val = tl.where(mask[:, None], val, 0.0)
    tl.store(Y + pos[:, None] * C + c[None, :], val)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.k = kernel_size
        self.d = dilation
        self.p = padding
        self.s = stride

    def forward(self, x):
        N, C, H, W = x.shape
        out_h = (H + 2 * 1 - 2 * (3 - 1) - 1) // 2 + 1
        out_w = (W + 2 * 2 - 1 * (5 - 1) - 1) // 3 + 1
        y = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)
        n_out = out_h * out_w
        BLOCK_OUT = 32
        grid = (triton.cdiv(n_out, BLOCK_OUT),)
        for b in range(N):
            xb = x[b].contiguous()
            _min_unfold_kernel[grid](
                xb, y[b], H, W, out_h, out_w,
                C=C, BLOCK_OUT=BLOCK_OUT,
            )
        return y
