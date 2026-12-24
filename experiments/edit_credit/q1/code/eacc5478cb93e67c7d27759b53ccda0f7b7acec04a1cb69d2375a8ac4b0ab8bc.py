import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch_size, in_channels, out_channels, length,
    kernel_size, stride, padding, dilation,
    pad_left, pad_right, pad_value,
    BLOCK_IC: tl.constexpr, BLOCK_L: tl.constexpr,
):
    # each program handles one batch, one output channel, BLOCK_L output positions
    b = tl.program_id(0)
    oc = tl.program_id(1)
    l0 = tl.program_id(2) * BLOCK_L

    # output positions
    lidx = l0 + tl.arange(0, BLOCK_L)
    lmask = lidx < length

    # For each output position l, the input positions are:
    # in_pos[l, k] = (l * stride) + padding - dilation * (kernel_size - 1) + k * dilation
    # x_idx = in_pos - pad_left
    # We load x[b, ic, x_idx] for all ic and all k

    # Load the input patch: shape [BLOCK_IC, BLOCK_L, kernel_size]
    # x layout: [batch, in_channels, length]
    # For output position l, kernel position k:
    #   x_idx = (l * stride) + padding - dilation * (kernel_size - 1) + k * dilation - pad_left
    xc = tl.arange(0, BLOCK_IC)
    kidx = tl.arange(0, kernel_size)

    # x_idx shape: [BLOCK_L, kernel_size]
    x_idx = (lidx[:, None] * stride) + padding - dilation * (kernel_size - 1) + kidx[None, :] * dilation - pad_left
    # x_idx shape: [BLOCK_L, kernel_size]

    # Load x values: shape [BLOCK_IC, BLOCK_L, kernel_size]
    # x[b, ic, x_idx[l, k]]
    xmask = (xc[:, None, None] < in_channels) & (x_idx[None, :, :] >= 0) & (x_idx[None, :, :] < length)
    xv = tl.load(x_ptr + b * in_channels * length + xc[:, None, None] * length + x_idx[None, :, :], mask=xmask, other=0.0)

    # Load weights: weight[oc, ic, k] shape [BLOCK_IC, kernel_size]
    wmask = xc[:, None] < in_channels
    wv = tl.load(weight_ptr + oc * in_channels * kernel_size + xc[:, None] * kernel_size + kidx[None, :], mask=wmask, other=0.0)

    # acc = sum over ic and k: xv[ic, l, k] * wv[ic, k]
    acc = tl.sum(xv * wv[None, :, :], axis=0)  # shape [BLOCK_L]

    # add bias
    bias_val = tl.load(bias_ptr + oc)
    result = acc + bias_val
    tl.store(out_ptr + b * out_channels * length + oc * length + lidx, result, mask=lmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, pad_value, padding_length):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation)
        self.pad = nn.ConstantPad1d(padding_length, pad_value)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.pad_value = pad_value
        self.padding_length = padding_length

    def forward(self, x):
        batch_size, in_channels, length = x.shape
        out_length = (length + self.padding_length[0] + self.padding_length[1] - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        out = torch.empty((batch_size, self.out_channels, out_length), device=x.device, dtype=x.dtype)
        BLOCK_L = 64
        BLOCK_IC = 8
        grid = (batch_size, self.out_channels, (out_length + BLOCK_L - 1) // BLOCK_L)
        _conv1d_kernel[grid](
            x, self.conv.weight, self.conv.bias, out,
            batch_size, in_channels, self.out_channels, length,
            self.kernel_size, self.stride, self.padding, self.dilation,
            self.padding_length[0], self.padding_length[1], self.pad_value,
            BLOCK_IC=BLOCK_IC, BLOCK_L=BLOCK_L,
        )
        return out
