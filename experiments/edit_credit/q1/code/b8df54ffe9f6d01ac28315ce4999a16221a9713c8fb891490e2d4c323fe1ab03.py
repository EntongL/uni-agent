import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_avgpool1d_kernel(
    x_ptr, out_ptr,
    channels, width, out_width,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // channels
    c = pid % channels

    row_ptr = x_ptr + (b * channels + c) * width

    for o in range(0, out_width, BLOCK_W):
        o_idx = o + tl.arange(0, BLOCK_W)
        o_mask = o_idx < out_width
        in_idx0 = o_idx * 2 - 1
        in_idx1 = o_idx * 2
        in_idx2 = o_idx * 2 + 1

        m0 = (in_idx0 >= 0) & (in_idx0 < width) & o_mask
        m1 = (in_idx1 >= 0) & (in_idx1 < width) & o_mask
        m2 = (in_idx2 >= 0) & (in_idx2 < width) & o_mask

        v0 = tl.load(row_ptr + in_idx0, mask=m0, other=0)
        v1 = tl.load(row_ptr + in_idx1, mask=m1, other=0)
        v2 = tl.load(row_ptr + in_idx2, mask=m2, other=0)

        v0 = tl.where(in_idx0 <= c, v0, 0)
        v1 = tl.where(in_idx1 <= c, v1, 0)
        v2 = tl.where(in_idx2 <= c, v2, 0)

        count0 = m0.to(v0.dtype)
        count1 = m1.to(v1.dtype)
        count2 = m2.to(v2.dtype)
        total_count = count0 + count1 + count2

        result = (v0 + v1 + v2) / total_count
        tl.store(out_ptr + (b * channels + c) * out_width + o_idx, result, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, width = x.shape
        out_width = (width + 2 * 1 - 3) // 2 + 1
        out = torch.empty((batch, channels, out_width), dtype=x.dtype, device=x.device)
        grid = (batch * channels,)
        _tril_avgpool1d_kernel[grid](x, out, channels, width, out_width, BLOCK_W=128)
        return out
