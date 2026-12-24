import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    x_ptr, out_ptr,
    C, H, W, kh, kw, shift,
    L, W_out,
    BLOCK_L: tl.constexpr,
):
    n = tl.program_id(0)
    l_tile = tl.program_id(1)

    l_start = l_tile * BLOCK_L
    l_indices = l_start + tl.arange(0, BLOCK_L)
    l_mask = l_indices < L

    out_i = l_indices // W_out
    out_j = l_indices % W_out

    for c in range(C):
        for ky in range(kh):
            for kx in range(kw):
                src_i = (out_i + ky - shift + H) % H
                src_j = (out_j + kx - shift + W) % W
                addr = (n * C + c) * H * W + src_i * W + src_j
                vals = tl.load(x_ptr + addr, mask=l_mask, other=0)
                out_ch = c * kh * kw + ky * kw + kx
                tl.store(out_ptr + (n * C * kh * kw + out_ch) * L + l_indices, vals, mask=l_mask)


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
        N, C, H, W = x.shape
        kh, kw = self.kernel_size
        H_out = H - kh + 1
        W_out = W - kw + 1
        L = H_out * W_out
        out = torch.empty((N, C * kh * kw, L), dtype=x.dtype, device=x.device)
        BLOCK_L = 128
        grid = (N, triton.cdiv(L, BLOCK_L))
        _roll_unfold_kernel[grid](
            x, out,
            C, H, W, kh, kw, self.shift_amount,
            L, W_out,
            BLOCK_L=BLOCK_L,
        )
        return out
