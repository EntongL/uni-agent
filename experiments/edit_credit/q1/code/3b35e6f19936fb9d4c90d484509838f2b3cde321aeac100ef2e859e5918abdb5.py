import torch
import triton
import triton.language as tl


@triton.jit
def _max_pool2d_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    OUT_W,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    t = tl.program_id(2)

    oh = t // BLOCK_W
    ow = t % BLOCK_W

    out_h = H // 2
    out_w = W // 2

    oh_idx = oh * BLOCK_H + tl.arange(0, BLOCK_H)
    ow_idx = ow * BLOCK_W + tl.arange(0, BLOCK_W)

    ih = 2 * oh_idx
    iw = 2 * ow_idx

    # Full 2-D input index for each of the 4 corners of the 2x2 pool window.
    idx00 = (ih[:, None] + 0) * W + (iw[None, :] + 0)
    idx01 = (ih[:, None] + 0) * W + (iw[None, :] + 1)
    idx10 = (ih[:, None] + 1) * W + (iw[None, :] + 0)
    idx11 = (ih[:, None] + 1) * W + (iw[None, :] + 1)

    # Bounds for each corner (handles odd H/W and edge tiles).
    b00 = (ih[:, None] + 0) < H
    b01 = (ih[:, None] + 0) < H
    b10 = (ih[:, None] + 1) < H
    b11 = (ih[:, None] + 1) < H
    w0 = (iw[None, :] + 0) < W
    w1 = (iw[None, :] + 1) < W

    m00 = b00 & w0
    m01 = b01 & w1
    m10 = b10 & w0
    m11 = b11 & w1

    NEG_INF = float('-inf')
    a = tl.load(x_ptr + (n * C + c) * H * W + idx00, mask=m00, other=NEG_INF)
    b = tl.load(x_ptr + (n * C + c) * H * W + idx01, mask=m01, other=NEG_INF)
    c_ = tl.load(x_ptr + (n * C + c) * H * W + idx10, mask=m10, other=NEG_INF)
    d = tl.load(x_ptr + (n * C + c) * H * W + idx11, mask=m11, other=NEG_INF)

    result = tl.maximum(tl.maximum(a, b), tl.maximum(c_, d))

    out_oh = tl.arange(0, BLOCK_H)
    out_ow = tl.arange(0, BLOCK_W)
    oidx = (oh * BLOCK_H + out_oh)[:, None] * OUT_W + (ow * BLOCK_W + out_ow)[None, :]
    omask = ((oh * BLOCK_H + out_oh) < out_h)[:, None] & ((ow * BLOCK_W + out_ow) < out_w)[None, :]
    tl.store(out_ptr + (n * C + c) * out_h * OUT_W + oidx, result, mask=omask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        out_h = H // 2
        out_w = W // 2
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK_H = 2
        BLOCK_W = 2

        num_oh = (out_h + BLOCK_H - 1) // BLOCK_H
        num_ow = (out_w + BLOCK_W - 1) // BLOCK_W

        grid = (N, C, num_oh * num_ow)
        _max_pool2d_kernel[grid](
            x, out, N, C, H, W,
            out_w,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
