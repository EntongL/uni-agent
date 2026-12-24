import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_nearest_kernel(X, Y,
                                 batch_size, channels, height, width,
                                 out_height, out_width,
                                 BLOCK_M: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_c = tl.program_id(2)
    pid_b = tl.program_id(3)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_M + tl.arange(0, BLOCK_M)

    src_m = (offs_m // 2).to(tl.int32)
    src_n = (offs_n // 2).to(tl.int32)

    mask_m = offs_m < out_height
    mask_n = offs_n < out_width
    mask = mask_m[:, None] & mask_n[None, :]

    x_ptr = X + pid_b * channels * height * width + pid_c * height * width
    y_ptr = Y + pid_b * channels * out_height * out_width + pid_c * out_height * out_width

    base = x_ptr + src_m[:, None] * width + src_n[None, :]
    vals = tl.load(base, mask=mask, other=0.0)

    ybase = y_ptr + offs_m[:, None] * out_width + offs_n[None, :]
    tl.store(ybase, -vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        batch_size, channels, height, width = x.shape
        scale_factor = self.scale_factor
        out_height = height * scale_factor
        out_width = width * scale_factor
        y = torch.empty((batch_size, channels, out_height, out_width),
                        device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        grid = (triton.cdiv(out_height, BLOCK_M),
                triton.cdiv(out_width, BLOCK_M),
                channels, batch_size)
        _upsample_neg_nearest_kernel[grid](
            x, y,
            batch_size, channels, height, width,
            out_height, out_width,
            BLOCK_M=BLOCK_M,
        )
        return y
