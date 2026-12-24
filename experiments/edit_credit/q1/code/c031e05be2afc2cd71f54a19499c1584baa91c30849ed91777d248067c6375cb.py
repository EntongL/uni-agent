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

        # Accumulate conv result
        result = tl.zeros((BLOCK_W,), dtype=x_ptr.dtype.element_ty)

        # Loop over kernel positions k
        for k in range(0, kernel_size):
            # Load weight slice for this k: shape (in_channels,)
            # weight[oc, ic, k] offset: oc * in_channels * kernel_size + ic * kernel_size + k
            ic = tl.arange(0, 4)
            ic_mask = ic < in_channels
            w_k = tl.load(
                weight_ptr + oc * in_channels * kernel_size + ic * kernel_size + k,
                mask=ic_mask,
                other=0.0,
            )  # (4,)

            # Load x[b, ic, wo + k] for all ic: shape (in_channels, BLOCK_W)
            x_slice = tl.load(
                x_ptr + b * in_channels * width
                + ic[:, None] * width
                + (wo[None, :] + k),
                mask=ic_mask[:, None] & wo_mask[None, :],
                other=0.0,
            )  # (4, BLOCK_W)

            # softplus
            x_sp = tl.log(1.0 + tl.exp(x_slice))

            # accumulate: sum over ic of w_k[ic] * x_sp[ic, :]
            result += tl.sum(w_k[:, None] * x_sp, axis=0)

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
