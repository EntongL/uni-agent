import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_avgpool1d_kernel(
    x_ptr, out_ptr,
    batch, channels, width, out_width,
    BLOCK_W: tl.constexpr,
):
    # Each program handles one (batch, channel) row.
    pid = tl.program_id(0)
    b = pid // channels
    c = pid % channels

    row_base = x_ptr + (b * channels + c) * width

    # output width for kernel=3, stride=2, padding=1:
    # out_width = (width + 2*1 - 3) // 2 + 1
    for o in range(0, out_width):
        # input positions: o*stride - padding + k for k in [0, kernel)
        # = o*2 - 1 + k  ->  2o-1, 2o, 2o+1
        pos0 = o * 2 - 1
        pos1 = o * 2
        pos2 = o * 2 + 1

        # load with bounds and tril masking (diagonal=0: keep col <= row? no)
        # tril on the last dim (width): element (i, j) kept if j <= i.
        # Here the "row index" within the width dim is the column position j.
        # Actually tril(x, 0) on a 3D tensor applies to the last two dims.
        # x shape: (batch, channels, width). tril applies to dims (channels, width).
        # element (c, w) kept if w <= c.
        # So for channel c, width position w is kept if w <= c, else 0.

        def load_at(pos):
            mask = (pos >= 0) & (pos < width)
            val = tl.load(row_base + pos, mask=mask, other=0.0)
            # tril mask: w <= c
            tril_mask = pos <= c
            val = tl.where(tril_mask, val, 0.0)
            return val

        v0 = load_at(pos0)
        v1 = load_at(pos1)
        v2 = load_at(pos2)

        # AvgPool1d with count_include_pad=False (default): divide by number
        # of valid (in-bounds) elements, not by kernel size.
        n0 = tl.where((pos0 >= 0) & (pos0 < width), 1.0, 0.0)
        n1 = tl.where((pos1 >= 0) & (pos1 < width), 1.0, 0.0)
        n2 = tl.where((pos2 >= 0) & (pos2 < width), 1.0, 0.0)
        count = n0 + n1 + n2

        result = (v0 + v1 + v2) / count

        out_idx = (b * channels + c) * out_width + o
        tl.store(out_ptr + out_idx, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernel_size = 3
        self.stride = 2
        self.padding = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, width = x.shape
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1
        out = torch.empty((batch, channels, out_width), device=x.device, dtype=x.dtype)

        grid = (batch * channels,)
        _tril_avgpool1d_kernel[grid](
            x, out,
            batch, channels, width, out_width,
            BLOCK_W=1,
        )
        return out
