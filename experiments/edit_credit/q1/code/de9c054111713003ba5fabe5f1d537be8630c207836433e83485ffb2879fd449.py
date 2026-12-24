import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_unfold_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    repeats, kernel_size, dilation,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, output_h, output_w) location.
    # Output layout from F.unfold: [batch, C*repeats*kh*kw, L] where L = oh*ow
    # Column index l = oh*ow + ow_idx
    # Within a column, the channel block is [c, r, kh, kw]
    #   offset = ((c*repeats + r)*kh + kh_i)*kw + kw_j
    # Input after repeat_interleave: channel c' = c*repeats + r
    #   value = x[b, c', h0 + kh_i*dilation, w0 + kw_j*dilation]
    # where h0 = oh, w0 = ow (stride 1, padding 0)

    pid = tl.program_id(0)
    # total output locations = batch * oh * ow
    oh = height - (kernel_size - 1) * dilation
    ow = width - (kernel_size - 1) * dilation
    loc_per_batch = oh * ow

    b = pid // loc_per_batch
    rem = pid % loc_per_batch
    oh_idx = rem // ow
    ow_idx = rem % ow

    l = rem  # column index in output

    # Loop over all output channels: C*repeats*kh*kw
    # We'll iterate over c, r, kh_i, kw_j
    for c in range(channels):
        for r in range(repeats):
            for kh_i in range(kernel_size):
                for kw_j in range(kernel_size):
                    h_src = oh_idx + kh_i * dilation
                    w_src = ow_idx + kw_j * dilation
                    val = tl.load(x_ptr + (b * channels + c) * height * width
                                  + h_src * width + w_src)
                    out_offset = ((c * repeats + r) * kernel_size + kh_i) * kernel_size + kw_j
                    tl.store(out_ptr + b * (channels * repeats * kernel_size * kernel_size) * loc_per_batch
                             + out_offset * loc_per_batch + l, val)


class ModelNew(nn.Module):
    def __init__(self, repeats, output_size, kernel_size, dilation):
        super().__init__()
        self.repeats = repeats
        self.output_size = output_size
        self.kernel_size = kernel_size
        self.dilation = dilation

    def forward(self, x):
        batch_size, channels, height, width = x.shape
        repeats = self.repeats
        kernel_size = self.kernel_size
        dilation = self.dilation
        oh = height - (kernel_size - 1) * dilation
        ow = width - (kernel_size - 1) * dilation
        out_channels = channels * repeats * kernel_size * kernel_size
        out = torch.empty((batch_size, out_channels, oh * ow),
                          dtype=x.dtype, device=x.device)
        grid = (batch_size * oh * ow,)
        _repeat_interleave_unfold_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            repeats, kernel_size, dilation,
            BLOCK=1,
        )
        return out
