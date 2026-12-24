import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_max_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    batch_size, in_channels, out_channels, width, kernel_size,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    oc = pid % out_channels
    b = pid // out_channels

    out_width = width - kernel_size + 1
    w_off = tl.arange(0, BLOCK_W)
    w_mask = w_off < out_width

    ic_off = tl.arange(0, 4)
    k_off = tl.arange(0, 4)
    ic_mask = ic_off < in_channels
    k_mask = k_off < kernel_size

    # weight[oc, ic, k] -> shape (4, 4)
    w_val = tl.load(weight_ptr + oc * in_channels * kernel_size
                    + ic_off[:, None] * kernel_size
                    + k_off[None, :],
                    mask=ic_mask[:, None] & k_mask[None, :], other=0.0)

    # x[b, ic, w + k] for w in [0, out_width), k in [0, kernel_size)
    pos = w_off[None, :, None] + k_off[None, None, :]
    pos_mask = (w_mask[None, :, None]) & (k_mask[None, None, :]) & (ic_mask[:, None, None])
    x_val = tl.load(x_ptr + b * in_channels * width
                    + ic_off[:, None, None] * width
                    + pos,
                    mask=pos_mask, other=0.0)

    # prod[ic, w, k] = w_val[ic, k] * x_val[ic, w, k]
    prod = w_val[:, None, :] * x_val
    # sum over k (axis=2), then over ic (axis=0)
    prod = tl.sum(prod, axis=2)  # shape (4, BLOCK_W)
    prod = tl.sum(prod, axis=0)  # shape (BLOCK_W,)

    cb = tl.load(conv_bias_ptr + oc)
    result = prod + cb

    b_val = tl.load(bias_ptr + oc)
    result = tl.maximum(result, b_val)

    tl.store(out_ptr + b * out_channels * out_width + oc * out_width + w_off,
             result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.width = 256

    def forward(self, x):
        out_width = self.width - self.kernel_size + 1
        out = torch.empty((x.shape[0], self.out_channels, out_width),
                          device=x.device, dtype=x.dtype)
        grid = (x.shape[0] * self.out_channels,)
        _conv1d_max_kernel[grid](
            x, self.conv.weight, self.conv.bias, self.bias, out,
            x.shape[0], self.in_channels, self.out_channels, self.width,
            self.kernel_size,
            BLOCK_W=256,
        )
        return out
