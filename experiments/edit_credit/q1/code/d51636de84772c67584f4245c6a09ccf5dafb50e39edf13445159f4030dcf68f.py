import torch
import triton
import triton.language as tl


@triton.jit
def _max_pool2d_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    OUT_W,
    NUM_OW,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    tile = tl.program_id(2)

    out_h = H // 2
    out_w = W // 2

    oh = tile // NUM_OW
    ow = tile % NUM_OW

    base = (n * C + c) * H * W

    oh_idx = oh * BLOCK_H + tl.arange(0, BLOCK_H)
    ow_idx = ow * BLOCK_W + tl.arange(0, BLOCK_W)

    oh_mask = oh_idx < out_h
    ow_mask = ow_idx < out_w

    ih0 = 2 * oh_idx
    iw0 = 2 * ow_idx

    ih = ih0[:, None, None, None] + tl.arange(0, 2)[None, None, :, None]
    iw = iw0[None, None, :, None] + tl.arange(0, 2)[None, :, None, None]

    mask = oh_mask[:, None, None, None] & ow_mask[None, None, :, None]

    vals = tl.load(x_ptr + base + ih * W + iw, mask=mask, other=float('-inf'))

    result = tl.max(vals, axis=(1, 3))

    out_base = (n * C + c) * out_h * out_w
    out_mask = oh_mask[:, None] & ow_mask[None, :]
    tl.store(out_ptr + out_base + oh_idx[:, None] * out_w + ow_idx[None, :],
             result, mask=out_mask)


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
            out_w, num_ow,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
