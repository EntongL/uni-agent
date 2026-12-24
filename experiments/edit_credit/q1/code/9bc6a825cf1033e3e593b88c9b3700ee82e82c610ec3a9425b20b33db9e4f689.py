import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    in_channels, out_channels, width, ksize,
    BLOCK_W: tl.constexpr,
):
    # Each program handles one (batch, out_channel) row over the output width.
    # Conv1d with stride=1, padding=0, dilation=1: out_width = width - ksize + 1
    pid = tl.program_id(0)
    oc = pid % out_channels
    bn = pid // out_channels

    out_width = width - ksize + 1
    w_idx = tl.arange(0, BLOCK_W)
    w_mask = w_idx < out_width

    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for k in range(ksize):
        p = w_idx + k
        p_mask = w_mask & (p < width)
        for ic in range(in_channels):
            xv = tl.load(x_ptr + (bn * in_channels + ic) * width + p,
                         mask=p_mask, other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + (oc * in_channels + ic) * ksize + k)
            acc += xv * wv

    acc += tl.load(b_ptr + oc)
    tl.store(out_ptr + (bn * out_channels + oc) * out_width + w_idx,
             acc.to(out_ptr.dtype.element_ty), mask=w_mask)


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
        weight = self.conv.weight
        bias = self.conv.bias
        BLOCK_W = 256
        grid = (B * C_out,)
        _conv1d_kernel[grid](
            x, weight, bias, out,
            C_in, C_out, W, K,
            BLOCK_W=BLOCK_W,
        )
        # add the module's extra bias (bias_shape broadcast over width)
        return out + self.bias
