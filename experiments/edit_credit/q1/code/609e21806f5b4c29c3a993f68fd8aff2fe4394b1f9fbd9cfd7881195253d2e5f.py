import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_forward(x, weight, bias, out,
                    N, C_in, C_out, W, K, padding,
                    BLOCK_W: tl.constexpr):
    # x: (N, C_in, W), weight: (C_out, C_in, K), bias: (C_out,)
    # out: (N, C_out, W)
    # Each program: one (batch, out_channel) pair
    batch_idx = tl.program_id(0)
    out_ch = tl.program_id(1)

    b = tl.load(bias + out_ch)

    for w_offset in range(0, W, BLOCK_W):
        w_pos = w_offset + tl.arange(0, BLOCK_W)
        w_mask = w_pos < W

        acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        for ic in range(0, C_in):
            for k in range(0, K):
                in_pos = w_pos + k - padding
                in_mask = (in_pos >= 0) & (in_pos < W) & w_mask
                x_val = tl.load(x + batch_idx * C_in * W + ic * W + in_pos,
                                mask=in_mask, other=0.0)
                w_val = tl.load(weight + out_ch * C_in * K + ic * K + k)
                acc += x_val * w_val

        acc += b
        tl.store(out + batch_idx * C_out * W + out_ch * W + w_pos,
                 acc.to(out.dtype.element_ty), mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim

    def forward(self, x):
        x = torch.transpose(x, 1, self.transpose_dim)

        N, C_in, W = x.shape
        C_out = self.conv1d.out_channels
        K = self.conv1d.kernel_size[0]
        padding = self.conv1d.padding[0]

        # First conv: transpose layer (C_in -> C_out)
        mid = torch.empty(N, C_out, W, device=x.device, dtype=x.dtype)
        grid1 = (N, C_out)
        _conv1d_forward[grid1](
            x, self.transpose.weight, self.transpose.bias, mid,
            N, C_in, C_out, W, K, padding,
            BLOCK_W=128,
        )

        # Second conv: conv1d layer (C_out -> C_out)
        out = torch.empty(N, C_out, W, device=x.device, dtype=x.dtype)
        grid2 = (N, C_out)
        _conv1d_forward[grid2](
            mid, self.conv1d.weight, self.conv1d.bias, out,
            N, C_out, C_out, W, K, padding,
            BLOCK_W=128,
        )

        return out
