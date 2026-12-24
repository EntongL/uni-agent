import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(
    x_ptr,
    y_ptr,
    B, C, H, W,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # one program per (b, h); reduce over C, tile over W
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H

    # base offset for x[b, c, h, w]: b*C*H*W + c*W*H + h*W + w
    cwh = W * H
    bh = b * C * H * W + h * W
    # y[b, 0, h, w]: b*H*W + h*W + w
    byh = b * H * W + h * W

    offs_w = tl.arange(0, BLOCK_W)
    offs_c = tl.arange(0, BLOCK_C)

    w_start = 0
    while w_start < W:
        m = tl.full((BLOCK_W,), float("-inf"), dtype=tl.float32)
        for c in range(0, C, BLOCK_C):
            # load (BLOCK_C, BLOCK_W): [c, w]
            offs = (bh + c * cwh + w_start + offs_w[None, :])
            # mask over w tail
            wmask = (w_start + offs_w) < W
            x2d = tl.load(x_ptr + offs, mask=wmask[None, :], other=float("-inf"))
            m = tl.maximum(m, tl.max(x2d, 0))
        m = tl.log2(m)
        ymask = (w_start + offs_w) < W
        tl.store(y_ptr + byh + w_start + offs_w, m, mask=ymask)
        w_start += BLOCK_W


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        y = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        BW = 128
        BC = 8  # 8 channels per tile * 128 w = 1024 elems ~ 4KB shared
        grid = (B * H,)
        _max_log2_kernel[grid](
            x, y, B, C, H, W,
            BLOCK_W=BW, BLOCK_C=BC,
        )
        return y
