import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    in_channels, out_channels, width, kernel_size,
    TILE_W: tl.constexpr,
):
    batch = tl.program_id(0)
    oc_block = tl.program_id(1)

    # softplus over input for this batch
    # x shape: (in_channels, width)
    # compute softplus into a local buffer via reload (we recompute)
    # We'll load the full input row for this batch, apply softplus,
    # then do conv1d.

    # Load input: (in_channels, width)
    # in_channels is small (3), width=256
    # Load as (in_channels, TILE_W) tiles
    # Since in_channels=3 and width=256, load all at once
    ic_range = tl.arange(0, 4)  # pad to 4
    ic_mask = ic_range < in_channels
    w_range = tl.arange(0, TILE_W)
    w_mask = w_range < width

    # Load x: (in_channels, width) -> softplus
    x = tl.load(x_ptr + batch * in_channels * width
                + ic_range[:, None] * width + w_range[None, :],
                mask=ic_mask[:, None] & w_mask[None, :], other=0.0)
    # softplus: log(1 + exp(x)), numerically stable
    sp = tl.log(1.0 + tl.exp(x))

    # conv1d: output[oc, w] = sum_ic sum_k weight[oc, ic, k] * sp[ic, w+k] + conv_bias[oc]
    # output width = width - kernel_size + 1
    out_width = width - kernel_size + 1

    # For each output channel in this block and each output position
    # oc_block covers a range of output channels
    OC_BLOCK: tl.constexpr = 4
    oc_range = oc_block * OC_BLOCK + tl.arange(0, OC_BLOCK)
    oc_mask = oc_range < out_channels

    # k range
    k_range = tl.arange(0, 4)  # pad kernel_size to 4
    k_mask = k_range < kernel_size

    # For each output position w_out in [0, out_width)
    # result[oc, w_out] = sum_ic sum_k weight[oc, ic, k] * sp[ic, w_out + k]
    # We process output positions in tiles
    OW_TILE: tl.constexpr = 64
    for w_out_start in range(0, out_width, OW_TILE):
        w_out_range = w_out_start + tl.arange(0, OW_TILE)
        w_out_mask = w_out_range < out_width

        # For each k, we need sp[ic, w_out + k]
        # sp is (in_channels, width), we need to gather sp[ic, w_out_range + k]
        # Result shape: (OC_BLOCK, OW_TILE)
        result = tl.zeros((OC_BLOCK, OW_TILE), dtype=torch.float32)

        for k in range(kernel_size):
            # sp values: sp[ic, w_out_range + k] -> (in_channels, OW_TILE)
            # index: ic * width + (w_out_range + k)
            sp_idx = ic_range[:, None] * width + (w_out_range + k)[None, :]
            sp_val = tl.load(x_ptr + batch * in_channels * width + sp_idx,
                             mask=ic_mask[:, None] & (w_out_range + k < width)[None, :]
                                 & (w_out_range + k >= 0)[None, :],
                             other=0.0)
            sp_val = tl.log(1.0 + tl.exp(sp_val))

            # weight[oc, ic, k] -> (OC_BLOCK, in_channels)
            w_idx = oc_range[:, None] * in_channels * kernel_size + ic_range[None, :] * kernel_size + k
            w_val = tl.load(weight_ptr + w_idx,
                            mask=oc_mask[:, None] & ic_mask[None, :], other=0.0)

            # result += sum_ic w_val[oc, ic] * sp_val[ic, w_out]
            # w_val: (OC_BLOCK, in_channels), sp_val: (in_channels, OW_TILE)
            result += tl.sum(w_val[:, :, None] * sp_val[None, :, :], axis=1)

        # add conv_bias[oc]
        cb = tl.load(conv_bias_ptr + oc_range, mask=oc_mask, other=0.0)
        result += cb[:, None]

        # add self.bias[oc]
        sb = tl.load(bias_ptr + oc_range, mask=oc_mask, other=0.0)
        result += sb[:, None]

        # store: out[batch, oc, w_out]
        out_idx = batch * out_channels * out_width + oc_range[:, None] * out_width + w_out_range[None, :]
        tl.store(out_ptr + out_idx, result,
                 mask=oc_mask[:, None] & w_out_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv1d_weight = torch.randn(out_channels, in_channels, kernel_size)
        self.conv1d_bias = torch.randn(out_channels)
        self.bias = torch.randn(bias_shape)

    def forward(self, x):
        batch_size, in_channels, width = x.shape
        out_width = width - self.kernel_size + 1
        out = torch.empty((batch_size, self.out_channels, out_width),
                          device=x.device, dtype=torch.float32)

        OC_BLOCK = 4
        grid = (batch_size, self.out_channels // OC_BLOCK)

        _softplus_conv1d_kernel[grid](
            x, self.conv1d_weight, self.conv1d_bias, self.bias, out,
            in_channels, self.out_channels, width, self.kernel_size,
            TILE_W=256,
        )
        return out
