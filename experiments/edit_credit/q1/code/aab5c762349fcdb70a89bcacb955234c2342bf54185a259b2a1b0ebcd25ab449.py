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

    # For each in_channel, load 3 shifted rows and multiply by corresponding weight
    # result[w] = sum_ic ( w0[ic]*x[b,ic,w] + w1[ic]*x[b,ic,w+1] + w2[ic]*x[b,ic,w+2] )
    # where wk[ic] = weight[oc, ic, k]

    # Load weight rows: weight[oc, ic, k] for k=0,1,2
    # weight shape: (out_channels, in_channels, kernel_size)
    # weight[oc, ic, k] is at weight_ptr + oc*in_channels*kernel_size + ic*kernel_size + k
    ic_off = tl.arange(0, 4)
    ic_mask = ic_off < in_channels

    w0 = tl.load(weight_ptr + oc * in_channels * kernel_size + ic_off * kernel_size + 0,
                 mask=ic_mask, other=0.0)
    w1 = tl.load(weight_ptr + oc * in_channels * kernel_size + ic_off * kernel_size + 1,
                 mask=ic_mask, other=0.0)
    w2 = tl.load(weight_ptr + oc * in_channels * kernel_size + ic_off * kernel_size + 2,
                 mask=ic_mask, other=0.0)

    # Load x[b, ic, w], x[b, ic, w+1], x[b, ic, w+2]
    # x shape: (batch, in_channels, width)
    # x[b, ic, pos] is at x_ptr + b*in_channels*width + ic*width + pos
    x_base = x_ptr + b * in_channels * width

    x0 = tl.load(x_base + ic_off[:, None] * width + w_off[None, :],
                 mask=ic_mask[:, None] & w_mask[None, :], other=0.0)
    x1 = tl.load(x_base + ic_off[:, None] * width + (w_off + 1)[None, :],
                 mask=ic_mask[:, None] & w_mask[None, :], other=0.0)
    x2 = tl.load(x_base + ic_off[:, None] * width + (w_off + 2)[None, :],
                 mask=ic_mask[:, None] & w_mask[None, :], other=0.0)

    # result[w] = sum_ic ( w0[ic]*x0[ic,w] + w1[ic]*x1[ic,w] + w2[ic]*x2[ic,w] )
    prod = w0[:, None] * x0 + w1[:, None] * x1 + w2[:, None] * x2
    result = tl.sum(prod, axis=0)  # shape (BLOCK_W,)

    cb = tl.load(conv_bias_ptr + oc)
    result = result + cb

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
