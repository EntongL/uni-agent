import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_kernel(
    x_ptr, other_ptr, weight_ptr, bias_ptr,
    out_ptr,
    N, C, H, W, eps,
    BLOCK: tl.constexpr,
):
    # NCHW layout: x[n, c, h, w], index = ((n * C + c) * H + h) * W + w
    # BatchNorm2d normalizes over (N, H, W) for each channel c.
    # In train mode: mean/var computed over N*H*W per channel.
    # We compute per-channel stats then apply.
    #
    # Grid: 256 programs. Each program handles a subset of channels.
    # For each channel, compute mean and var over all N*H*W elements,
    # then normalize and xor.
    #
    # Total elements per channel: N * H * W
    # Total channels: C
    #
    # Strategy: each program handles one or more channels.
    # For C=64 and 256 programs, each program handles 1 channel (64 programs active,
    # rest idle). Or we can split differently.
    #
    # Simpler: loop over all channels, each program handles channels [pid, pid+256, ...]
    # but C=64 so only 64 programs do work.
    #
    # Even simpler for correctness: each program handles one channel.
    # Grid = (C,) but instructions say fixed grid of 256.
    # Use grid=256, each program handles channel = pid if pid < C else idle.

    pid = tl.program_id(0)
    if pid >= C:
        return

    c = pid
    # Compute mean and var for channel c over all N*H*W elements
    spatial = H * W  # 32*32 = 1024
    total_per_channel = N * spatial  # 128 * 1024 = 131072

    local_sum = tl.zeros([1], dtype=tl.float32)
    local_sumsq = tl.zeros([1], dtype=tl.float32)

    # Loop over all elements of this channel
    # Channel c data is at offset: c * spatial, stride N * spatial between channels
    # Element (n, h, w) in channel c is at: (c * N + n) * spatial + h * W + w
    # Wait, NCHW: index = n * C * H * W + c * H * W + h * W + w
    # So for fixed c, elements are at: n * C * spatial + c * spatial + h * W + w
    # for n in [0, N), h in [0, H), w in [0, W)
    # That's N blocks of spatial consecutive elements, stride C*spatial apart.

    channel_stride = C * spatial  # stride between consecutive n for fixed c
    base = c * spatial

    for n in range(0, N):
        offset = n * channel_stride + base
        for hw in range(0, spatial, BLOCK):
            idx = offset + hw + tl.arange(0, BLOCK)
            mask = (hw + tl.arange(0, BLOCK)) < spatial
            vals = tl.load(x_ptr + idx, mask=mask, other=0.0)
            local_sum += tl.sum(vals)
            local_sumsq += tl.sum(vals * vals)

    count = total_per_channel.to(tl.float32)
    mean = local_sum / count
    var = local_sumsq / count - mean * mean
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var + eps)

    # Apply normalization and xor
    w_c = tl.load(weight_ptr + c)
    b_c = tl.load(bias_ptr + c)

    for n in range(0, N):
        offset = n * channel_stride + base
        for hw in range(0, spatial, BLOCK):
            idx = offset + hw + tl.arange(0, BLOCK)
            mask = (hw + tl.arange(0, BLOCK)) < spatial
            x_val = tl.load(x_ptr + idx, mask=mask, other=0.0)
            other_val = tl.load(other_ptr + idx, mask=mask, other=0.0)
            x_norm = (x_val - mean) / std
            y = x_norm * w_c + b_c
            result = tl.bitwise_xor(y.to(tl.int32), other_val.to(tl.int32)).to(tl.float32)
            tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        eps = self.batch_norm.eps
        grid = (256,)
        BLOCK = 1024

        _bn_xor_kernel[grid](
            x, self.other, self.batch_norm.weight, self.batch_norm.bias,
            out, N, C, H, W, eps,
            BLOCK=BLOCK,
        )
        return out
