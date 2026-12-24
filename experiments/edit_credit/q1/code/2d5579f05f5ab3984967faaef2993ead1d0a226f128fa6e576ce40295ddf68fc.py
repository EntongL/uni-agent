import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    in_channels, out_channels, width, kernel_size,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)

    out_width = width - kernel_size + 1

    for w0 in range(0, out_width, BLOCK_W):
        wo = w0 + tl.arange(0, BLOCK_W)
        wo_mask = wo < out_width

        # Load full x tile for all ic and all k positions at once
        # x[b, ic, wo + k] for ic in [0, in_channels), k in [0, kernel_size)
        ic = tl.arange(0, 4)
        k = tl.arange(0, 4)
        ic_mask = ic < in_channels
        k_mask = k < kernel_size

        # Load x as (BLOCK_W, in_channels, kernel_size)
        # offset: b * in_channels * width + ic * width + (wo + k)
        x_tile = tl.load(
            x_ptr + b * in_channels * width
            + ic[None, :, None] * width
            + (wo[:, None, None] + k[None, None, :]),
            mask=wo_mask[:, None, None] & ic_mask[None, :, None] & k_mask[None, None, :],
            other=0.0,
        )  # (BLOCK_W, 4, 4)

        # softplus
        x_sp = tl.log(1.0 + tl.exp(x_tile))  # (BLOCK_W, 4, 4)

        # Load weight: w[ic, k] = weight[oc, ic, k]
        # offset: oc * in_channels * kernel_size + ic * kernel_size + k
        w = tl.load(
            weight_ptr + oc * in_channels * kernel_size + ic[:, None] * kernel_size + k[None, :],
            mask=ic_mask[:, None] & k_mask[None, :],
            other=0.0,
        )  # (4, 4)

        # conv: for each wo, sum over ic and k: w[ic, k] * x_sp[wo, ic, k]
        # x_sp is (BLOCK_W, 4, 4), w is (4, 4)
        # result[wo] = sum(ic, k) w[ic, k] * x_sp[wo, ic, k]
        result = tl.sum(x_sp * w[None, :, :], axis=1)  # sum over ic -> (BLOCK_W, 4)
        result = tl.sum(result, axis=1)  # sum over k -> (BLOCK_W,)

        cb = tl.load(conv_bias_ptr + oc)
        mb = tl.load(bias_ptr + oc)

        tl.store(
            out_ptr + (b * out_channels + oc) * out_width + wo,
            result + cb + mb,
            mask=wo_mask,
        )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out_width = x.shape[2] - self.conv1d.kernel_size[0] + 1
        out = torch.empty(
            (x.shape[0], self.conv1d.out_channels, out_width),
            device=x.device, dtype=x.dtype,
        )
        grid = (x.shape[0], self.conv1d.out_channels)
        _softplus_conv1d_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            self.conv1d.in_channels, self.conv1d.out_channels, x.shape[2], self.conv1d.kernel_size[0],
            BLOCK_W=64,
        )
        return out
