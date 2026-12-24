import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    width, out_width,
    IN_C: tl.constexpr,
    OUT_C: tl.constexpr,
    KSIZE: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Conv1d (stride=1, padding=0, dilation=1), NCHW layout.
    # out[bn, oc, w] = sum_ic sum_k x[bn, ic, w + k] * w[ic, oc, k] + bias[oc]
    # One program per batch row; computes all OUT_C output channels at once.
    bn = tl.program_id(0)

    w_idx = tl.arange(0, BLOCK_W)
    w_mask = w_idx < out_width
    oc_idx = tl.arange(0, OUT_C)
    ic_idx = tl.arange(0, IN_C)

    acc = tl.zeros((BLOCK_W, OUT_C), dtype=tl.float32)
    for k in tl.static_range(KSIZE):
        p = w_idx + k
        p_mask = w_mask & (p < width)
        # x_tile: (BLOCK_W, IN_C)
        x_tile = tl.load(x_ptr + (bn * IN_C) * width + p[:, None]
                         + ic_idx[None, :],
                         mask=p_mask[:, None], other=0.0)
        # w_tile: (IN_C, OUT_C); weight[ic, oc, k] -> w_ptr + ic*OUT_C*KSIZE + oc*KSIZE + k
        w_tile = tl.load(w_ptr + ic_idx[:, None] * OUT_C * KSIZE
                         + oc_idx[None, :] * KSIZE + k)
        acc += tl.dot(x_tile, w_tile)

    acc += tl.load(b_ptr + oc_idx)[None, :]
    tl.store(out_ptr + (bn * OUT_C + oc_idx[None, :]) * out_width + w_idx[:, None],
             acc.to(out_ptr.dtype.element_ty), mask=w_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        B, C_in, W = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        out_width = W - K + 1
        out = torch.empty((B, C_out, out_width), device=x.device, dtype=x.dtype)
        BLOCK_W = 256
        grid = (B,)
        _conv1d_kernel[grid](
            x, self.conv.weight, self.conv.bias, out,
            W, out_width,
            IN_C=C_in,
            OUT_C=C_out,
            KSIZE=K,
            BLOCK_W=BLOCK_W,
        )
        # add the module's extra bias (bias_shape broadcast over width)
        return out + self.bias
