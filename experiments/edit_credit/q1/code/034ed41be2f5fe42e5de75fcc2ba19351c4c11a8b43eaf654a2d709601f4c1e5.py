import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_first(x_ptr, weight_ptr, bias_ptr, out_ptr,
                  in_channels, out_channels, kernel_size, width,
                  BLOCK_W: tl.constexpr, BLOCK_IC: tl.constexpr):
    # First conv: in_channels(3) -> out_channels(64), kernel_size=5, padding=2
    # x: (batch, in_channels, width)
    # weight: (out_channels, in_channels, kernel_size)
    # bias: (out_channels,)
    # out: (batch, out_channels, width)
    pid = tl.program_id(0)
    batch = pid // out_channels
    oc = pid % out_channels

    bias = tl.load(bias_ptr + oc)
    padding = (kernel_size - 1) // 2

    for w_start in range(0, width, BLOCK_W):
        w_offsets = w_start + tl.arange(0, BLOCK_W)
        w_mask = w_offsets < width

        acc = tl.zeros((BLOCK_W,), dtype=tl.float32)

        # in_channels is small (3), so we can load all at once
        for k in range(kernel_size):
            # Load x[batch, :, w_offsets + k - padding] shape (BLOCK_IC,)
            ic_offsets = tl.arange(0, BLOCK_IC)
            ic_mask = ic_offsets < in_channels
            x_idx = w_offsets + k - padding
            x_mask = w_mask & (x_idx >= 0) & (x_idx < width)
            # x shape: (in_channels, width), load (BLOCK_IC, BLOCK_W)
            x_val = tl.load(x_ptr + (batch * in_channels + ic_offsets) * width + x_idx[None, :],
                            mask=ic_mask[:, None] & x_mask[None, :], other=0.0)
            # weight shape: (out_channels, in_channels, kernel_size)
            # load weight[oc, :, k] shape (BLOCK_IC,)
            w_val = tl.load(weight_ptr + (oc * in_channels + ic_offsets) * kernel_size + k,
                            mask=ic_mask, other=0.0)
            # acc += sum over ic of x_val * w_val
            acc += tl.sum(x_val * w_val[None, :], axis=0)

        acc += bias
        tl.store(out_ptr + (batch * out_channels + oc) * width + w_offsets,
                 acc, mask=w_mask)


@triton.jit
def _conv1d_second(x_ptr, weight_ptr, bias_ptr, out_ptr,
                   channels, kernel_size, width,
                   BLOCK_W: tl.constexpr, BLOCK_IC: tl.constexpr):
    # Second conv: channels(64) -> channels(64), kernel_size=5, padding=2
    # x: (batch, channels, width)
    # weight: (channels, channels, kernel_size)
    # bias: (channels,)
    # out: (batch, channels, width)
    pid = tl.program_id(0)
    batch = pid // channels
    oc = pid % channels

    bias = tl.load(bias_ptr + oc)
    padding = (kernel_size - 1) // 2

    for w_start in range(0, width, BLOCK_W):
        w_offsets = w_start + tl.arange(0, BLOCK_W)
        w_mask = w_offsets < width

        acc = tl.zeros((BLOCK_W,), dtype=tl.float32)

        # Process input channels in blocks of BLOCK_IC
        for ic_start in range(0, channels, BLOCK_IC):
            ic_offsets = ic_start + tl.arange(0, BLOCK_IC)
            ic_mask = ic_offsets < channels

            for k in range(kernel_size):
                x_idx = w_offsets + k - padding
                x_mask = w_mask & (x_idx >= 0) & (x_idx < width)
                # Load x[batch, ic_offsets, w_offsets] shape (BLOCK_IC, BLOCK_W)
                x_val = tl.load(x_ptr + (batch * channels + ic_offsets)[:, None] * width + x_idx[None, :],
                                mask=ic_mask[:, None] & x_mask[None, :], other=0.0)
                # Load weight[oc, ic_offsets, k] shape (BLOCK_IC,)
                w_val = tl.load(weight_ptr + (oc * channels + ic_offsets) * kernel_size + k,
                                mask=ic_mask, other=0.0)
                acc += tl.sum(x_val * w_val[:, None], axis=0)

        acc += bias
        tl.store(out_ptr + (batch * channels + oc) * width + w_offsets,
                 acc, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        x = torch.transpose(x, 1, self.transpose_dim)

        batch_size = x.shape[0]
        width = x.shape[2]

        mid = torch.empty((batch_size, self.out_channels, width), device=x.device, dtype=x.dtype)
        grid1 = (batch_size * self.out_channels,)
        _conv1d_first[grid1](
            x, self.transpose.weight, self.transpose.bias, mid,
            self.in_channels, self.out_channels, self.kernel_size, width,
            BLOCK_W=128, BLOCK_IC=4,
        )

        out = torch.empty((batch_size, self.out_channels, width), device=x.device, dtype=x.dtype)
        grid2 = (batch_size * self.out_channels,)
        _conv1d_second[grid2](
            mid, self.conv1d.weight, self.conv1d.bias, out,
            self.out_channels, self.kernel_size, width,
            BLOCK_W=128, BLOCK_IC=8,
        )

        return out
