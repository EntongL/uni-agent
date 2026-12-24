import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, C, H, W, BLOCK_W: tl.constexpr, BLOCK_C: tl.constexpr):
    # x: (B, C, H, W) contiguous. cumsum along dim=1 (C, size 3), then mish.
    # Each program handles one (b, h, w-tile): loads (BLOCK_C, BLOCK_W) tile,
    # cumsums along the C axis (axis 0), stores.
    b = tl.program_id(0)
    h = tl.program_id(1)
    wt = tl.program_id(2)
    offs_w = wt * BLOCK_W + tl.arange(0, BLOCK_W)
    offs_c = tl.arange(0, BLOCK_C)
    mask_w = offs_w < W
    mask_c = offs_c < C
    base = X + (b * C * H + h) * W
    ptr = base + offs_c[:, None] * (H * W) + offs_w[None, :]
    x = tl.load(ptr, mask=mask_c[:, None] & mask_w[None, :], other=0.0).to(tl.float32)
    acc = tl.cumsum(x, axis=0)
    y = acc * tl.sigmoid(acc)
    tl.store(Out + (b * C * H + h) * W + offs_c[:, None] * (H * W) + offs_w[None, :],
             y.to(Out.dtype.element_ty), mask=mask_c[:, None] & mask_w[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        BLOCK_W = 128
        BLOCK_C = 4
        grid = (B, H, W // BLOCK_W)
        _cumsum_mish_kernel[grid](x, out, C, H, W, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C)
        return out
