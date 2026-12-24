import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_avgpool1d_kernel(
    x_ptr, out_ptr,
    batch, channels, width, out_width,
):
    # Each program handles one (batch, channel) row.
    pid = tl.program_id(0)
    b = pid // channels
    c = pid % channels

    row_base = x_ptr + (b * channels + c) * width

    for o in range(0, out_width):
        # input positions for kernel=3, stride=2, padding=1:
        # 2o-1, 2o, 2o+1
        pos0 = o * 2 - 1
        pos1 = o * 2
        pos2 = o * 2 + 1

        # load pos0
        m0 = (pos0 >= 0) & (pos0 < width)
        v0 = tl.load(row_base + pos0, mask=m0, other=0.0)
        v0 = tl.where(pos0 <= c, v0, 0.0)

        # load pos1
        m1 = (pos1 >= 0) & (pos1 < width)
        v1 = tl.load(row_base + pos1, mask=m1, other=0.0)
        v1 = tl.where(pos1 <= c, v1, 0.0)

        # load pos2
        m2 = (pos2 >= 0) & (pos2 < width)
        v2 = tl.load(row_base + pos2, mask=m2, other=0.0)
        v2 = tl.where(pos2 <= c, v2, 0.0)

        # AvgPool1d count_include_pad=False: divide by in-bounds count
        n0 = tl.where(m0, 1.0, 0.0)
        n1 = tl.where(m1, 1.0, 0.0)
        n2 = tl.where(m2, 1.0, 0.0)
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
        )
        return out
