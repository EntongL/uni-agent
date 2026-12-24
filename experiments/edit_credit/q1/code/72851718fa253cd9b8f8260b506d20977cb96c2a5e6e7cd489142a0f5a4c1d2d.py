import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    batch_size, width,
    IN_CHANNELS: tl.constexpr,
    OUT_CHANNELS: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)
    out_width = width - KERNEL_SIZE + 1
    w_off = tl.arange(0, BLOCK_W)
    w_mask = w_off < out_width
    ic_off = tl.arange(0, IN_CHANNELS)
    k_off = tl.arange(0, KERNEL_SIZE)
    # Load weight[oc, :, :] -> shape [IN_CHANNELS, KERNEL_SIZE]
    w_data = tl.load(weight_ptr + oc * IN_CHANNELS * KERNEL_SIZE + ic_off * KERNEL_SIZE + k_off)
    # result[o] = sum_ic sum_k x_softplus[b, ic, o+k] * w_data[ic, k]
    result = tl.zeros((BLOCK_W,), dtype=x_ptr.dtype.element_ty)
    for k in tl.range(0, KERNEL_SIZE):
        # Load x[b, :, o+k] for o in [0, BLOCK_W) -> columns o+k
        cols = w_off + k
        col_mask = cols < width
        x_slice = tl.load(x_ptr + b * IN_CHANNELS * width + ic_off * width + cols,
                          mask=col_mask[None, :], other=0.0)
        x_sp = tl.log(1.0 + tl.exp(x_slice))
        # w_data[:, k] shape [IN_CHANNELS]
        wk = tl.load(weight_ptr + oc * IN_CHANNELS * KERNEL_SIZE + ic_off * KERNEL_SIZE + k)
        result += tl.sum(x_sp * wk[:, None], axis=0)
    conv_b = tl.load(conv_bias_ptr + oc)
    model_b = tl.load(bias_ptr + oc)
    result = result + conv_b + model_b
    tl.store(out_ptr + b * OUT_CHANNELS * out_width + oc * out_width + w_off,
             result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        batch_size = x.shape[0]
        width = x.shape[2]
        out_width = width - self.kernel_size + 1
        out = torch.empty((batch_size, self.out_channels, out_width), device=x.device, dtype=x.dtype)
        BLOCK_W = 256
        grid = (batch_size, self.out_channels)
        _softplus_conv1d_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            batch_size, width,
            IN_CHANNELS=self.in_channels,
            OUT_CHANNELS=self.out_channels,
            KERNEL_SIZE=self.kernel_size,
            BLOCK_W=BLOCK_W,
        )
        return out
