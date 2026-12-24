import torch
import triton
import triton.language as tl


@triton.jit
def _max_pool2d_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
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

    # 2x2 input block corners
    ih0 = 2 * oh_idx          # [BLOCK_H]
    iw0 = 2 * ow_idx          # [BLOCK_W]

    m00 = oh_mask[:, None] & ow_mask[None, :]
    m01 = oh_mask[:, None] & ow_mask[None, :]
    m10 = oh_mask[:, None] & ow_mask[None, :]
    m11 = oh_mask[:, None] & ow_mask[None, :]

    v00 = tl.load(x_ptr + base + (ih0[:, None]) * W + (iw0[None, :]), mask=m00, other=float('-inf'))
    v01 = tl.load(x_ptr + base + (ih0[:, None]) * W + (iw0[None, :] + 1), mask=m01, other=float('-inf'))
    v10 = tl.load(x_ptr + base + (ih0[:, None] + 1) * W + (iw0[None, :]), mask=m10, other=float('-inf'))
    v11 = tl.load(x_ptr + base + (ih0[:, None] + 1) * W + (iw0[None, :] + 1), mask=m11, other=float('-inf'))

    result = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))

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
            num_ow,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
