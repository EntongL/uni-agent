import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    in_channels, out_channels, width, kernel_size,
):
    batch = tl.program_id(0)
    oc_block = tl.program_id(1)

    ic_range = tl.arange(0, 4)
    ic_mask = ic_range < in_channels

    out_width = width - kernel_size + 1

    OC_BLOCK: tl.constexpr = 4
    oc_range = oc_block * OC_BLOCK + tl.arange(0, OC_BLOCK)
    oc_mask = oc_range < out_channels

    OW_TILE: tl.constexpr = 64
    for w_out_start in range(0, out_width, OW_TILE):
        w_out_range = w_out_start + tl.arange(0, OW_TILE)
        w_out_mask = w_out_range < out_width

        result = tl.zeros((OC_BLOCK, OW_TILE), dtype=tl.float32)

        for k in range(kernel_size):
            sp_idx = ic_range[:, None] * width + (w_out_range + k)[None, :]
            raw_val = tl.load(x_ptr + batch * in_channels * width + sp_idx,
                             mask=ic_mask[:, None] & (w_out_range + k < width)[None, :],
                             other=0.0)
            # Match nn.Softplus(beta=1, threshold=20):
            # if x > 20: softplus = x
            # else: softplus = log(1 + exp(x))
            sp_val = tl.where(raw_val > 20.0, raw_val, tl.log(1.0 + tl.exp(raw_val)))

            w_idx = oc_range[:, None] * in_channels * kernel_size + ic_range[None, :] * kernel_size + k
            w_val = tl.load(weight_ptr + w_idx,
                            mask=oc_mask[:, None] & ic_mask[None, :], other=0.0)

            result += tl.sum(w_val[:, :, None] * sp_val[None, :, :], axis=1)

        cb = tl.load(conv_bias_ptr + oc_range, mask=oc_mask, other=0.0)
        result += cb[:, None]

        sb = tl.load(bias_ptr + oc_range, mask=oc_mask, other=0.0)
        result += sb[:, None]

        out_idx = batch * out_channels * out_width + oc_range[:, None] * out_width + w_out_range[None, :]
        tl.store(out_ptr + out_idx, result,
                 mask=oc_mask[:, None] & w_out_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size, in_channels, width = x.shape
        out_width = width - self.conv1d.kernel_size[0] + 1
        out = torch.empty((batch_size, self.conv1d.out_channels, out_width),
                          device=x.device, dtype=torch.float32)

        OC_BLOCK = 4
        grid = (batch_size, self.conv1d.out_channels // OC_BLOCK)

        _softplus_conv1d_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            in_channels, self.conv1d.out_channels, width, self.conv1d.kernel_size[0],
        )
        return out
