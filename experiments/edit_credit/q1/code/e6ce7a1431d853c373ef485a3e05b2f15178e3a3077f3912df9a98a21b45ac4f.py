import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(x, weight, bias, out,
                   C_in, C_out, W, K, padding,
                   BLOCK_OC: tl.constexpr, BLOCK_W: tl.constexpr):
    # x: (N, C_in, W), weight: (C_out, C_in, K), bias: (C_out,)
    # out: (N, C_out, W)
    # Grid: (N, C_out // BLOCK_OC, W // BLOCK_W)
    batch_idx = tl.program_id(0)
    oc_block = tl.program_id(1)
    w_block = tl.program_id(2)

    # Output channel range
    oc_start = oc_block * BLOCK_OC
    oc_pos = oc_start + tl.arange(0, BLOCK_OC)
    oc_mask = oc_pos < C_out

    # Output width range
    w_start = w_block * BLOCK_W
    w_pos = w_start + tl.arange(0, BLOCK_W)
    w_mask = w_pos < W

    # Accumulator
    acc = tl.zeros((BLOCK_OC, BLOCK_W), dtype=tl.float32)

    # Iterate over input channels and kernel positions
    for ic in range(0, C_in):
        for k in range(0, K):
            # weight[oc_pos, ic, k]: (BLOCK_OC,)
            w_val = tl.load(weight + oc_pos * C_in * K + ic * K + k,
                            mask=oc_mask, other=0.0)
            # x[batch_idx, ic, w_pos + k - padding]: (BLOCK_W,)
            in_pos = w_pos + k - padding
            in_mask = (in_pos >= 0) & (in_pos < W) & w_mask
            x_val = tl.load(x + batch_idx * C_in * W + ic * W + in_pos,
                            mask=in_mask, other=0.0)
            acc += w_val[:, None] * x_val[None, :]

    # Add bias
    b = tl.load(bias + oc_pos, mask=oc_mask, other=0.0)
    acc += b[:, None]

    # Store result
    out_ptr = out + batch_idx * C_out * W + oc_pos[:, None] * W + w_pos[None, :]
    tl.store(out_ptr, acc.to(out.dtype.element_ty),
             mask=oc_mask[:, None] & w_mask[None, :])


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

        mid = torch.empty(N, C_out, W, device=x.device, dtype=torch.float32)
        out = torch.empty(N, C_out, W, device=x.device, dtype=torch.float32)

        BLOCK_OC = 64
        BLOCK_W = 64

        # First conv: (N, C_in, W) -> (N, C_out, W)
        grid1 = (N, C_out // BLOCK_OC, W // BLOCK_W)
        _conv1d_kernel[grid1](
            x, self.transpose.weight, self.transpose.bias, mid,
            C_in, C_out, W, K, padding,
            BLOCK_OC=BLOCK_OC, BLOCK_W=BLOCK_W,
            num_warps=4,
        )

        # Second conv: (N, C_out, W) -> (N, C_out, W)
        grid2 = (N, C_out // BLOCK_OC, W // BLOCK_W)
        _conv1d_kernel[grid2](
            mid, self.conv1d.weight, self.conv1d.bias, out,
            C_out, C_out, W, K, padding,
            BLOCK_OC=BLOCK_OC, BLOCK_W=BLOCK_W,
            num_warps=4,
        )

        return out
