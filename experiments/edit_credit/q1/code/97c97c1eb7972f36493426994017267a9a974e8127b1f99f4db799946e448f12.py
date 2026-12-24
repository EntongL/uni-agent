import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_adaptive_avg_pool2d_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    out_h, out_w,
    BLOCK_OH: tl.constexpr,
    BLOCK_OW: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)

    base = x_ptr + (n * C + c) * H * W
    out_base = out_ptr + (n * C + c) * out_h * out_w

    oh = tl.arange(0, BLOCK_OH)
    ow = tl.arange(0, BLOCK_OW)
    oh_mask = oh < out_h
    ow_mask = ow < out_w

    in_h_start = (H * oh) // out_h
    in_h_end = (H * (oh + 1)) // out_h
    in_w_start = (W * ow) // out_w
    in_w_end = (W * (ow + 1)) // out_w

    h_off = tl.arange(0, BLOCK_H)
    w_off = tl.arange(0, BLOCK_W)

    # gather the input tile for each output cell
    rows = in_h_start[:, None] + h_off[None, :]
    cols = in_w_start[:, None] + w_off[None, :]
    h_mask = h_off[None, :] < (in_h_end - in_h_start)[:, None]
    w_mask = w_off[None, :] < (in_w_end - in_w_start)[:, None]
    mask = h_mask & w_mask

    ptrs = base + rows * W + cols
    vals = tl.load(ptrs, mask=mask, other=0.0)
    vals = tl.minimum(tl.maximum(vals, 0.0), 1.0)

    count = tl.sum(tl.where(mask, 1.0, 0.0), axis=1)
    result = tl.sum(vals, axis=1) / count

    out_ptrs = out_base + oh * out_w + ow
    tl.store(out_ptrs, result, mask=oh_mask & ow_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, pooling_size):
        super().__init__()
        self.pooling_size = pooling_size

    def forward(self, x):
        N, C, H, W = x.shape
        out_h, out_w = self.pooling_size
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)

        in_h_max = (H + out_h - 1) // out_h
        in_w_max = (W + out_w - 1) // out_w
        BLOCK_H = max(16, triton.next_power_of_2(in_h_max))
        BLOCK_W = max(16, triton.next_power_of_2(in_w_max))
        BLOCK_OH = triton.next_power_of_2(out_h)
        BLOCK_OW = triton.next_power_of_2(out_w)

        grid = (N, C)
        _clamp_adaptive_avg_pool2d_kernel[grid](
            x, out, N, C, H, W, out_h, out_w,
            BLOCK_OH=BLOCK_OH, BLOCK_OW=BLOCK_OW,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
