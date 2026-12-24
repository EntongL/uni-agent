import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convtranspose_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    N, C_in, C_out, H_in, W_in, H_out, W_out,
    stride, pad, out_pad, ksize,
    BLOCK_N: tl.constexpr,
    SPATIAL: tl.constexpr,
):
    n = tl.program_id(0)
    co_block = tl.program_id(1)
    spatial_id = tl.program_id(2)
    h = spatial_id // W_out
    w = spatial_id % W_out

    co = co_block * BLOCK_N + tl.arange(0, BLOCK_N)
    co_mask = co < C_out

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for ci in range(C_in):
        for kh in range(ksize):
            for kw in range(ksize):
                hi = (h + pad - kh) // stride
                wi = (w + pad - kw) // stride
                valid_h = (h + pad - kh) % stride == 0
                valid_w = (w + pad - kw) % stride == 0
                valid = valid_h & valid_w & (hi >= 0) & (hi < H_in) & (wi >= 0) & (wi < W_in)
                if valid:
                    x_val = tl.load(x_ptr + n * C_in * H_in * W_in + ci * H_in * W_in + hi * W_in + wi)
                    w_val = tl.load(w_ptr + co * C_in * ksize * ksize + ci * ksize * ksize + kh * ksize + kw,
                                   mask=co_mask, other=0.0)
                    acc += x_val * w_val

    bias_val = tl.load(bias_ptr + co, mask=co_mask, other=0.0)
    acc += bias_val

    out_ptr_offset = n * C_out * H_out * W_out + co * H_out * W_out + h * W_out + w
    tl.store(out_ptr + out_ptr_offset, acc, mask=co_mask)


@triton.jit
def _relu_maxpool_kernel(
    in_ptr, out_ptr,
    N, C, H_in, W_in, H_out, W_out,
    BLOCK_C: tl.constexpr,
):
    n = tl.program_id(0)
    c_block = tl.program_id(1)
    spatial_id = tl.program_id(2)
    h = spatial_id // W_out
    w = spatial_id % W_out

    c = c_block * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < C

    max_val = tl.full((BLOCK_C,), float('-inf'), dtype=tl.float32)
    for dh in tl.static_range(2):
        for dw in tl.static_range(2):
            ih = 2 * h + dh
            iw = 2 * w + dw
            val = tl.load(in_ptr + n * C * H_in * W_in + c * H_in * W_in + ih * W_in + iw,
                          mask=c_mask, other=float('-inf'))
            val = tl.maximum(val, 0.0)
            max_val = tl.maximum(max_val, val)

    tl.store(out_ptr + n * C * H_out * W_out + c * H_out * W_out + h * W_out + w,
             max_val, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.has_bias = bias
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None

    def forward(self, x):
        H_in, W_in = x.shape[2], x.shape[3]
        H_out = (H_in - 1) * self.stride - 2 * self.padding + self.kernel_size + self.output_padding
        W_out = (W_in - 1) * self.stride - 2 * self.padding + self.kernel_size + self.output_padding
        N = x.shape[0]
        C_in = self.in_channels
        C_out = self.out_channels

        device = x.device
        deconv_out = torch.empty(N, C_out, H_out, W_out, device=device, dtype=torch.float32)

        BLOCK_N = 16
        spatial = H_out * W_out
        grid1 = (N, C_out // BLOCK_N, spatial)
        _convtranspose_kernel[grid1](
            x, self.weight, self.bias, deconv_out,
            N, C_in, C_out, H_in, W_in, H_out, W_out,
            self.stride, self.padding, self.output_padding, self.kernel_size,
            BLOCK_N=BLOCK_N,
            SPATIAL=spatial,
        )

        H_pool = H_out // 2
        W_pool = W_out // 2
        result = torch.empty(N, C_out, H_pool, W_pool, device=device, dtype=torch.float32)

        BLOCK_C = 16
        grid2 = (N, C_out // BLOCK_C, H_pool * W_pool)
        _relu_maxpool_kernel[grid2](
            deconv_out, result,
            N, C_out, H_out, W_out, H_pool, W_pool,
            BLOCK_C=BLOCK_C,
        )

        return result
