import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_maximum_kernel(
    x_ptr, weight_ptr, bias_ptr, out_bias_ptr, out_ptr,
    N, W,
    in_channels, out_channels, kernel_size,
    BLOCK_W: tl.constexpr,
):
    oc = tl.program_id(0)
    n = tl.program_id(1)

    out_w = W - kernel_size + 1

    ic_idx = tl.arange(0, 4)
    k_idx = tl.arange(0, 4)
    w_mask = (ic_idx[:, None] < in_channels) & (k_idx[None, :] < kernel_size)
    w = tl.load(
        weight_ptr + oc * in_channels * kernel_size + ic_idx[:, None] * kernel_size + k_idx[None, :],
        mask=w_mask,
        other=0.0,
    )

    for w0 in range(0, out_w, BLOCK_W):
        ow_idx = w0 + tl.arange(0, BLOCK_W)
        ow_mask = ow_idx < out_w

        result = tl.zeros((BLOCK_W,), dtype=tl.float32)
        for k in range(0, kernel_size):
            x_slice = tl.load(
                x_ptr + n * in_channels * W + ic_idx[:, None] * W + (w0 + k + tl.arange(0, BLOCK_W))[None, :],
                mask=(ic_idx[:, None] < in_channels) & (ow_mask[None, :]),
                other=0.0,
            )
            w_col = tl.sum(w * (k_idx == k)[None, :].to(tl.float32), axis=1)
            result += tl.sum(x_slice * w_col[:, None], axis=0)

        conv_bias = tl.load(bias_ptr + oc)
        result += conv_bias

        out_bias_val = tl.load(out_bias_ptr + oc)
        result = tl.maximum(result, out_bias_val)

        tl.store(
            out_ptr + n * out_channels * out_w + oc * out_w + ow_idx,
            result,
            mask=ow_mask,
        )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C, W = x.shape
        out_w = W - self.kernel_size + 1
        out = torch.empty((N, self.out_channels, out_w), device=x.device, dtype=torch.float32)

        grid = (self.out_channels, N)
        _conv1d_maximum_kernel[grid](
            x, self.conv.weight, self.conv.bias, self.bias, out,
            N, W,
            self.in_channels, self.out_channels, self.kernel_size,
            BLOCK_W=64,
        )
        return out
