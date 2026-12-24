import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    x_ptr, out_ptr,
    batch, channels, height, width,
    kh, kw,
    out_height, out_width,
    BLOCK: tl.constexpr,
):
    bc = tl.program_id(0)
    b = bc // channels
    c = bc % channels

    plane_ptr = x_ptr + (b * channels + c) * height * width

    for oh_start in range(0, out_height, BLOCK):
        for ow_start in range(0, out_width, BLOCK):
            oh_idx = oh_start + tl.arange(0, BLOCK)
            ow_idx = ow_start + tl.arange(0, BLOCK)
            oh_mask = oh_idx < out_height
            ow_mask = ow_idx < out_width

            max_val = tl.full([BLOCK, BLOCK], float('-inf'), dtype=tl.float32)

            for kh_i in range(kh):
                for kw_i in range(kw):
                    ih = oh_idx + kh_i
                    iw = ow_idx + kw_i
                    in_mask = (ih < height) & (iw < width) & oh_mask & ow_mask
                    vals = tl.load(
                        plane_ptr + ih * width + iw,
                        mask=in_mask,
                        other=float('-inf'),
                    )
                    max_val = tl.maximum(max_val, vals)

            leaky = tl.where(max_val > 0, max_val, 0.01 * max_val)
            elu = tl.where(leaky > 0, leaky, tl.exp(leaky) - 1)

            out_idx = (b * channels + c) * out_height * out_width
            tl.store(
                out_ptr + out_idx + oh_idx * out_width + ow_idx,
                elu,
                mask=oh_mask & ow_mask,
            )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh = kernel_size[0]
            self.kw = kernel_size[1]
        else:
            self.kh = kernel_size
            self.kw = kernel_size

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        out_height = height - self.kh + 1
        out_width = width - self.kw + 1
        out = torch.empty((batch, channels, out_height, out_width), device=x.device, dtype=x.dtype)

        grid = (batch * channels,)
        _maxpool_leakyrelu_elu_kernel[grid](
            x, out,
            batch, channels, height, width,
            self.kh, self.kw,
            out_height, out_width,
            BLOCK=32,
        )
        return out
