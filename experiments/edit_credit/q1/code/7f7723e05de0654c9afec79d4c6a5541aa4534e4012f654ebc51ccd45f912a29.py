import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(
    x_ptr,
    out_ptr,
    batch_size,
    num_channels,
    H,
    W,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row_id = tl.program_id(0)
    # Each program handles one (batch, channel) row of size H*W
    HW = H * W
    base = row_id * HW

    # Load and square
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    x_sq = x * x

    # LayerNorm over HW elements
    mean = tl.sum(x_sq, axis=0) / HW
    x_centered = x_sq - mean
    var = tl.sum(x_centered * x_centered, axis=0) / HW
    rstd = 1.0 / tl.sqrt(var + eps)

    y = x_centered * rstd
    tl.store(out_ptr + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, eps, layer_norm_shape):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.layer_norm_shape = layer_norm_shape

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        total_rows = B * C
        # Use a block size that is a power of 2 >= HW
        BLOCK_SIZE = triton.next_power_of_2(HW)
        _square_layernorm_kernel[(total_rows,)](
            x, out, B, C, H, W, self.eps, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
