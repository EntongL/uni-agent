import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    shift_amount, kh, kw,
    BLOCK_KH: tl.constexpr, BLOCK_KW: tl.constexpr,
):
    # Each program handles one (batch, channel) pair.
    # Output layout from F.unfold: [N, C*kh*kw, L] where L = (H-kh+1)*(W-kw+1)
    # For each output position (i, j) in the unfolded grid:
    #   out[n, c*kh*kw + ki*kw + kj, (i*(W-kw+1)) + j] = rolled_x[n, c, i+ki, j+kj]
    # rolled_x[n, c, h, w] = x[n, c, (h - shift) % H, (w - shift) % W]

    n = tl.program_id(0)
    c = tl.program_id(1)

    out_h = height - kh + 1
    out_w = width - kw + 1

    # Loop over output rows in blocks of BLOCK_KH
    for i0 in range(0, out_h, BLOCK_KH):
        i = i0 + tl.arange(0, BLOCK_KH)
        i_mask = i < out_h
        for j0 in range(0, out_w, BLOCK_KW):
            j = j0 + tl.arange(0, BLOCK_KW)
            j_mask = j < out_w

            # For each (ki, kj) in the kernel, load the patch value
            # and scatter to the correct output position
            for ki in range(0, kh):
                for kj in range(0, kw):
                    # Source coordinates in the original (pre-roll) tensor
                    # rolled_x[n, c, i+ki, j+kj] = x[n, c, (i+ki-shift)%H, (j+kj-shift)%W]
                    src_h = (i + ki - shift_amount) % height
                    src_w = (j + kj - shift_amount) % width

                    # Load from x: shape [BLOCK_KH, BLOCK_KW]
                    vals = tl.load(
                        x_ptr + (n * channels + c) * height * width
                        + src_h[:, None] * width + src_w[None, :],
                        mask=i_mask[:, None] & j_mask[None, :],
                        other=0.0,
                    )

                    # Store to out: out[n, c*kh*kw + ki*kw + kj, i*out_w + j]
                    # out shape: [N, C*kh*kw, L], L = out_h * out_w
                    out_idx = (i * out_w + j)  # [BLOCK_KH, BLOCK_KW]
                    channel_idx = c * kh * kw + ki * kw + kj
                    tl.store(
                        out_ptr + n * (channels * kh * kw) * (out_h * out_w)
                        + channel_idx * (out_h * out_w)
                        + out_idx,
                        vals,
                        mask=i_mask & j_mask,
                    )


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.height = height
        self.width = width

    def forward(self, x):
        n, c, h, w = x.shape
        kh, kw = self.kernel_size
        out_h = h - kh + 1
        out_w = w - kw + 1
        out = torch.empty((n, c * kh * kw, out_h * out_w), device=x.device, dtype=x.dtype)

        grid = (n, c)
        _roll_unfold_kernel[grid](
            x, out,
            n, c, h, w,
            self.shift_amount, kh, kw,
            BLOCK_KH=8, BLOCK_KW=8,
        )
        return out
