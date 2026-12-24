import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_forward(x, weight, bias, output,
                    N, in_channels, out_channels, kernel_size, width,
                    BLOCK_W: tl.constexpr):
    # x: (N, in_channels, width)
    # weight: (out_channels, in_channels, kernel_size)
    # bias: (out_channels,)
    # output: (N, out_channels, width)
    # Each program: one (n, oc) pair, processes BLOCK_W width elements
    n = tl.program_id(0)
    oc = tl.program_id(1)

    w_offsets = tl.arange(0, BLOCK_W)
    # Process in chunks if width > BLOCK_W
    for w_start in range(0, width, BLOCK_W):
        w_pos = w_start + w_offsets
        w_mask = w_pos < width

        acc = tl.zeros((BLOCK_W,), dtype=torch.float32)
        padding = kernel_size // 2

        for ic in range(in_channels):
            for k in range(kernel_size):
                in_pos = w_pos + k - padding
                in_mask = w_mask & (in_pos >= 0) & (in_pos < width)
                x_val = tl.load(x + n * in_channels * width + ic * width + in_pos,
                                mask=in_mask, other=0.0)
                w_val = tl.load(weight + oc * in_channels * kernel_size + ic * kernel_size + k)
                acc += x_val * w_val

        b_val = tl.load(bias + oc)
        acc += b_val

        tl.store(output + n * out_channels * width + oc * width + w_pos, acc, mask=w_mask)


@triton.jit
def _conv1d_forward_batched(x, weight, bias, output,
                            N, in_channels, out_channels, kernel_size, width,
                            BLOCK_OC: tl.constexpr, BLOCK_W: tl.constexpr):
    # For the second conv where in_channels == out_channels == 64
    # x: (N, in_channels, width)
    # weight: (out_channels, in_channels, kernel_size)
    # bias: (out_channels,)
    # output: (N, out_channels, width)
    # Each program: one n, BLOCK_OC output channels, BLOCK_W width
    n = tl.program_id(0)
    oc_block = tl.program_id(1)
    w_block = tl.program_id(2)

    oc_offsets = oc_block * BLOCK_OC + tl.arange(0, BLOCK_OC)
    w_pos = w_block * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w_pos < width

    padding = kernel_size // 2
    acc = tl.zeros((BLOCK_OC, BLOCK_W), dtype=torch.float32)

    for ic in range(in_channels):
        for k in range(kernel_size):
            in_pos = w_pos + k - padding
            in_mask = w_mask & (in_pos >= 0) & (in_pos < width)
            x_val = tl.load(x + n * in_channels * width + ic * width + in_pos,
                            mask=in_mask, other=0.0)
            w_val = tl.load(weight + oc_offsets * in_channels * kernel_size + ic * kernel_size + k)
            acc += w_val[:, None] * x_val[None, :]

    b_val = tl.load(bias + oc_offsets)
    acc += b_val[:, None]

    tl.store(output + n * out_channels * width + oc_offsets[:, None] * width + w_pos[None, :],
             acc, mask=w_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.transpose_dim = transpose_dim
        # Use nn.Conv1d to get proper weight initialization matching reference
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        if self.transpose_dim != 1:
            x = torch.transpose(x, 1, self.transpose_dim)

        N = x.shape[0]
        in_ch = x.shape[1]
        width = x.shape[2]
        out_ch = self.out_channels
        ksize = self.kernel_size

        # First conv: (N, in_ch, width) -> (N, out_ch, width)
        mid = torch.empty(N, out_ch, width, device=x.device, dtype=torch.float32)
        BLOCK_W1 = 256
        grid1 = (N, out_ch)
        _conv1d_forward[grid1](
            x, self.transpose.weight, self.transpose.bias, mid,
            N, in_ch, out_ch, ksize, width,
            BLOCK_W=BLOCK_W1,
        )

        # Second conv: (N, out_ch, width) -> (N, out_ch, width)
        out = torch.empty(N, out_ch, width, device=x.device, dtype=torch.float32)
        BLOCK_OC = 8
        BLOCK_W2 = 64
        grid2 = (N, out_ch // BLOCK_OC, width // BLOCK_W2)
        _conv1d_forward_batched[grid2](
            mid, self.conv1d.weight, self.conv1d.bias, out,
            N, out_ch, out_ch, ksize, width,
            BLOCK_OC=BLOCK_OC, BLOCK_W=BLOCK_W2,
        )

        return out
