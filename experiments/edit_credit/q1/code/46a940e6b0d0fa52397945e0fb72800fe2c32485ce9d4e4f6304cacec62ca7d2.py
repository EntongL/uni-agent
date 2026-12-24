import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad_kernel(
    x_ptr,
    y_ptr,
    # input spatial dims
    in_n, in_c, in_h, in_w,
    # output spatial dims
    out_n, out_c, out_h, out_w,
    # padding applied to each dim (constant)
    pad,
    # input strides (elements)
    sx_n, sx_c, sx_h, sx_w,
    # output strides (elements)
    sy_n, sy_c, sy_h, sy_w,
    BLOCK: tl.constexpr,
):
    # Each program handles one (n, c, h) row of the output and loops over w.
    pid = tl.program_id(0)
    rows = in_n * in_c * in_h
    row = pid // BLOCK
    # Loop tiles over programs using num_programs so a fixed grid works.
    num_prog = tl.num_programs(0)

    for r in tl.range(row, rows, num_prog):
        n = r // (in_c * in_h)
        rem = r % (in_c * in_h)
        c = rem // in_h
        h = rem % in_h

        # output row offset (base pointer for this row)
        # output position for input (n, c, h, w) is (n, c, h+pad, w+pad)
        base_out = (
            n * sy_n
            + c * sy_c
            + (h + pad) * sy_h
            + pad * sy_w
        )
        base_in = n * sx_n + c * sx_c + h * sx_h

        for w0 in range(0, in_w, BLOCK):
            w_off = w0 + tl.arange(0, BLOCK)
            mask = w_off < in_w
            xv = tl.load(x_ptr + base_in + w_off * sx_w, mask=mask)
            yv = tl.maximum(xv, 0.0)
            tl.store(y_ptr + base_out + w_off * sy_w, yv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        pad = self.padding_size
        out_n, out_c, out_h, out_w = n, c, h + 2 * pad, w + 2 * pad
        y = torch.zeros((out_n, out_c, out_h, out_w), device=x.device, dtype=x.dtype)

        sx_n, sx_c, sx_h, sx_w = x.stride()
        sy_n, sy_c, sy_h, sy_w = y.stride()

        BLOCK = 256
        rows = n * c * h
        # fixed grid of 256 programs; loop tiles with num_programs(0)
        grid = (256,)
        _relu_pad_kernel[grid](
            x, y,
            n, c, h, w,
            out_n, out_c, out_h, out_w,
            pad,
            sx_n, sx_c, sx_h, sx_w,
            sy_n, sy_c, sy_h, sy_w,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return y
