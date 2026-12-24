import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(x_ptr, w_ptr, out_ptr,
                        H, W, C, N,
                        BH, BW,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # x has shape (N, C, H, W) contiguous, total = N*C*H*W
    w = offs % W
    h = (offs // W) % H
    c = (offs // (W * H)) % C
    n = offs // (W * H * C)

    x_off = n * (C * H * W) + c * (H * W) + h * W + w
    x_val = tl.load(x_ptr + x_off)

    # weight has shape (N, C, H+2, W+2) contiguous; pad=1 -> h+1, w+1
    w_off = n * (C * (H + 2) * (W + 2)) + c * ((H + 2) * (W + 2)) + (h + 1) * (W + 2) + (w + 1)
    w_val = tl.load(w_ptr + w_off)

    y = x_val + w_val * x_val
    out_off = n * (C * (H + 2) * (W + 2)) + c * ((H + 2) * (W + 2)) + (h + 1) * (W + 2) + (w + 1)
    tl.store(out_ptr + out_off, y)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        N, C, H, W = x.shape
        Hout = H + 2 * self.pad_height
        Wout = W + 2 * self.pad_width
        total = N * C * H * W
        out = torch.empty((N, C, Hout, Wout), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_addcmul_kernel[grid](
            x, self.weight, out,
            H, W, C, N,
            H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
