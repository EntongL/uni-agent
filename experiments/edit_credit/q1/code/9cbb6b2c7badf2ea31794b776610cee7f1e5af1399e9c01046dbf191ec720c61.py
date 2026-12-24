import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_adaptive_avg_pool2d_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    out_h, out_w,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    idx = tl.program_id(2)
    oh = idx // out_w
    ow = idx % out_w

    in_h_start = (H * oh) // out_h
    in_h_end = (H * (oh + 1)) // out_h
    in_w_start = (W * ow) // out_w
    in_w_end = (W * (ow + 1)) // out_w

    h_off = tl.arange(0, BLOCK_H)
    w_off = tl.arange(0, BLOCK_W)

    h_mask = h_off < (in_h_end - in_h_start)
    w_mask = w_off < (in_w_end - in_w_start)

    rows = in_h_start + h_off
    cols = in_w_start + w_off

    base = x_ptr + (n * C + c) * H * W
    ptrs = base + rows[:, None] * W + cols[None, :]
    mask = h_mask[:, None] & w_mask[None, :]
    vals = tl.load(ptrs, mask=mask, other=0.0)
    vals = tl.minimum(tl.maximum(vals, 0.0), 1.0)

    count = tl.sum(tl.where(mask, 1.0, 0.0))
    result = tl.sum(vals) / count

    tl.store(out_ptr + (n * C + c) * out_h * out_w + idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self, pooling_size):
        super().__init__()
        self.pooling_size = pooling_size
        self._out = None

    def forward(self, x):
        N, C, H, W = x.shape
        out_h, out_w = self.pooling_size
        if self._out is None or self._out.shape[0] != N or self._out.shape[1] != C:
            self._out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)
        out = self._out

        in_h_max = (H + out_h - 1) // out_h
        in_w_max = (W + out_w - 1) // out_w
        BLOCK_H = max(16, triton.next_power_of_2(in_h_max))
        BLOCK_W = max(16, triton.next_power_of_2(in_w_max))

        grid = (N, C, out_h * out_w)
        _clamp_adaptive_avg_pool2d_kernel[grid](
            x, out, N, C, H, W, out_h, out_w,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
