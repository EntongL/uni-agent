import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(x_ptr, w_ptr, out_ptr,
                        H, W, NCH, total,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # x has shape (N, C, H, W) contiguous, total = N*C*H*W
    x_flat = tl.load(x_ptr + offs, mask=mask)

    # weight has shape (N, C, H+2, W+2) contiguous
    rem = offs % W
    nrem = offs // W
    r = nrem % H
    ncr = nrem // H
    c = ncr % C
    n = ncr // C
    widx = n * (C * (H + 2) * (W + 2)) + c * ((H + 2) * (W + 2)) + (r + 1) * (W + 2) + (rem + 1)
    w_flat = tl.load(w_ptr + widx, mask=mask)

    y = x_flat + w_flat * x_flat
    tl.store(out_ptr + offs, y, mask=mask)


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
            H, W, C, total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
