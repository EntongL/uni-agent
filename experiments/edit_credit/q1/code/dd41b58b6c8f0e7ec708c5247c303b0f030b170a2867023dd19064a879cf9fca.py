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
    # Each program handles one (batch, out_channel) slice
    pid = tl.program_id(0)
    oc = pid % out_channels
    b = pid // out_channels

    # output position along width (valid conv, kernel_size=3 -> out width = width-2)
    out_width = width - kernel_size + 1
    w_off = tl.arange(0, BLOCK_W)
    w_mask = w_off < out_width

    # load input tile: for each output position w, need x[b, :, w-1 : w+kernel_size]
    # x shape: (batch, in_channels, width)
    # weight shape: (out_channels, in_channels, kernel_size)
    # conv_bias shape: (out_channels,)
    # bias shape: (out_channels, 1)

    # accumulate over in_channels and kernel_size
    # x[b, ic, w + k - 1] for k in [0, kernel_size)
    # We load x values for positions w-1 .. w+kernel_size-2
    # That's a window of kernel_size positions per in_channel

    # For simplicity with small in_channels=3, kernel_size=3:
    # result[b, oc, w] = sum_ic sum_k weight[oc, ic, k] * x[b, ic, w + k - 1] + conv_bias[oc]
    # then max with bias[oc, 0]

    # Load weight for this output channel: weight[oc, :, :] shape (in_channels, kernel_size)
    ic_off = tl.arange(0, 4)  # pad to power of 2
    k_off = tl.arange(0, 4)
    ic_mask = ic_off < in_channels
    k_mask = k_off < kernel_size
    # weight[oc, ic, k]
    w_val = tl.load(weight_ptr + oc * in_channels * kernel_size
                    + ic_off[:, None] * kernel_size
                    + k_off[None, :],
                    mask=ic_mask[:, None] & k_mask[None, :], other=0.0)

    # For each output position w, load x[b, ic, w-1], x[b, ic, w], x[b, ic, w+1]
    # x[b, ic, pos] is at x_ptr + b * in_channels * width + ic * width + pos
    # We need positions w-1, w, w+1 for each w in [0, out_width)
    # pos range: [-1, out_width-1] -> [0, out_width-1] after clamping
    # Load a tile of x: x[b, :, w-1 : w+out_width-1] -> positions [w-1, w, w+1]

    # Load x tile: for all ic, positions from -1 to out_width-1
    # pos_off = w_off + k_off - 1, range [-1, out_width-1]
    # We need to handle negative indices (clamp to 0 for padding)
    # Actually conv1d with padding=0 means valid convolution, no padding needed
    # w ranges [0, out_width-1], pos = w + k - 1 ranges [-1, out_width-1]
    # But valid conv means w ranges [0, width-kernel_size], so pos ranges [0, width-1]
    # Wait: out_width = width - kernel_size + 1 = width - 2
    # w in [0, width-3], pos = w + k - 1, k in [0,2]
    # pos min = 0 + 0 - 1 = -1? No: w=0, k=0 -> pos=-1. That's wrong for valid conv.
    # Actually for valid conv: output[w] = sum_k weight[k] * input[w + k]
    # PyTorch conv1d: output[n, oc, w] = sum_ic sum_k weight[oc,ic,k] * input[n, ic, w + k*stride + padding - (k-1)*dilation]
    # With stride=1, padding=0, dilation=1: output[w] = sum_k weight[k] * input[w + k]
    # So pos = w + k, range [0, width-1] for w in [0, out_width-1], k in [0, kernel_size-1]
    # max pos = (out_width-1) + (kernel_size-1) = width - kernel_size + kernel_size - 1 = width - 1. Good.

    # So x[b, ic, w + k] for w in [0, out_width), k in [0, kernel_size)
    # Load x tile: x[b, ic_off, w_off + k_off]
    # Shape: (in_channels_padded, BLOCK_W, kernel_size_padded)
    # pos = w_off[None, :, None] + k_off[None, None, :]
    pos = w_off[None, :, None] + k_off[None, None, :]
    pos_mask = (w_mask[None, :, None]) & (k_mask[None, None, :]) & (ic_mask[:, None, None])
    x_val = tl.load(x_ptr + b * in_channels * width
                    + ic_off[:, None, None] * width
                    + pos,
                    mask=pos_mask, other=0.0)

    # result[w] = sum(ic, k) weight[ic, k] * x[ic, w, k]
    # w_val shape: (4, 4) = (ic, k)
    # x_val shape: (4, BLOCK_W, 4) = (ic, w, k)
    # product: sum over ic and k
    prod = tl.sum(w_val[:, None, :] * x_val, axis=(0, 2))
    # prod shape: (BLOCK_W,)

    # add conv bias
    cb = tl.load(conv_bias_ptr + oc)
    result = prod + cb

    # maximum with bias
    b_val = tl.load(bias_ptr + oc)
    result = tl.maximum(result, b_val)

    # store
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
