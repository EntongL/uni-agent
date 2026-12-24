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
    # grid: (out_channels, N)
    oc = tl.program_id(0)
    n = tl.program_id(1)

    # x is (N, in_channels, W)
    # weight is (out_channels, in_channels, kernel_size)
    # conv1d: valid, no padding, stride 1, dilation 1
    # output width = W - kernel_size + 1

    out_w = W - kernel_size + 1

    # load weight for this output channel: (in_channels, kernel_size)
    # weight layout: (out_channels, in_channels, kernel_size)
    w_idx = tl.arange(0, 4)  # in_channels <= 4
    k_idx = tl.arange(0, 4)  # kernel_size <= 4
    w_mask = (w_idx < in_channels) & (k_idx < kernel_size)
    # weight[oc, ic, k] at offset oc * in_channels * kernel_size + ic * kernel_size + k
    w = tl.load(
        weight_ptr + oc * in_channels * kernel_size + w_idx[:, None] * kernel_size + k_idx[None, :],
        mask=w_mask[:, None],
        other=0.0,
    )

    # process output in blocks of BLOCK_W
    for w0 in range(0, out_w, BLOCK_W):
        ow_idx = w0 + tl.arange(0, BLOCK_W)
        ow_mask = ow_idx < out_w

        # For each output position ow, we need x[n, ic, ow + k] for k in [0, kernel_size)
        # Load x tile: (in_channels, BLOCK_W + kernel_size - 1)
        # x[n, ic, pos] at offset n * in_channels * W + ic * W + pos
        x_start = w0
        x_end = w0 + BLOCK_W + kernel_size - 1
        x_len = x_end - x_start  # BLOCK_W + kernel_size - 1

        # We need to compute: out[oc, ow] = sum_ic sum_k x[n, ic, ow + k] * w[ic, k]
        # For ow in [w0, w0+BLOCK_W), ow+k ranges over [w0, w0+BLOCK_W+kernel_size-1)

        # Load x as (in_channels, x_len)
        x_pos = x_start + tl.arange(0, BLOCK_W + 4)  # pad to power of 2
        x_mask = (tl.arange(0, BLOCK_W + 4) < x_len)
        x_tile = tl.load(
            x_ptr + n * in_channels * W + w_idx[:, None] * W + x_pos[None, :],
            mask=(w_idx[:, None] < in_channels) & x_mask[None, :],
            other=0.0,
        )

        # Compute convolution via sliding window
        # out[ow] = sum_ic sum_k x_tile[ic, ow - w0 + k] * w[ic, k]
        # For each k, we need x_tile[:, k:k+BLOCK_W]
        result = tl.zeros((BLOCK_W,), dtype=torch.float32)
        for k in tl.range(0, kernel_size):
            # x_tile[:, k : k + BLOCK_W]
            x_slice = tl.load(
                x_ptr + n * in_channels * W + w_idx[:, None] * W + (w0 + k + tl.arange(0, BLOCK_W))[None, :],
                mask=(w_idx[:, None] < in_channels) & (ow_mask[None, :]),
                other=0.0,
            )
            # sum over in_channels: x_slice (in_channels, BLOCK_W) * w[:, k] (in_channels,)
            result += tl.sum(x_slice * w[:, k][:, None], axis=0)

        # add conv bias
        conv_bias = tl.load(bias_ptr + oc)
        result += conv_bias

        # maximum with out_bias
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
