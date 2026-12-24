import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_gelu_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    num_features, height, width, eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one channel (feature).
    c = tl.program_id(0)
    # Total elements in this channel: height * width
    total = height * width
    # Compute mean and variance over the channel (batch, height, width)
    # x layout: (batch, num_features, height, width)
    # For channel c, elements are at x[b, c, h, w] for all b, h, w
    # stride between batch elements = num_features * height * width
    batch_stride = num_features * height * width
    # We need to sum over all batch, height, width for this channel
    # Total elements = batch * height * width
    # We don't know batch directly, but total elements for channel = batch * height * width
    # Let's compute: the tensor is (batch, num_features, height, width)
    # For a given channel c, the elements are strided by batch_stride in batch dim
    # and contiguous in h, w dims.

    # Actually, let's just iterate over all elements for this channel.
    # The channel data is: for b in range(batch): x[b*num_features*height*width + c*height*width : (b+1)*num_features*height*width + c*height*width]
    # We need batch size. Let's pass it.

    # Simpler approach: pass batch size as a parameter.
    # But we can compute it: total_elements = batch * num_features * height * width
    # We'll just loop over the flat array picking out this channel's elements.

    # Let me reconsider: pass batch as a parameter.
    # For now, let's use a different approach: each program handles one (channel, batch) slice
    # and we do a two-pass or use atomics.

    # Actually simplest: one program per channel, loop over all batch*height*width elements.
    # We need to know batch. Let's add it as a parameter.

    # For this kernel, let's just do: program_id(0) = channel
    # Loop over all elements in that channel across all batches.
    # Element (b, c, h, w) is at flat index: ((b * num_features + c) * height + h) * width + w
    # For fixed c, as b, h, w vary:
    #   b varies: stride = num_features * height * width
    #   h varies: stride = width
    #   w varies: stride = 1

    # We need batch size. Let's compute from total size.
    # Actually, let's just pass batch as an extra arg. For now use a workaround:
    # The total number of elements in the tensor is batch * num_features * height * width.
    # We can get this from the pointer's shape if we pass it, but Triton doesn't give that.
    # Let's just pass batch explicitly.

    # I'll restructure: pass batch as a parameter.
    pass


@triton.jit
def _bn_gelu_kernel_v2(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch, num_features, height, width, eps,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    # For channel c, iterate over all (b, h, w) elements
    # Flat index for (b, c, h, w) = (b * num_features + c) * height * width + h * width + w
    # Number of elements per channel = batch * height * width
    total = batch * height * width

    # Pass 1: compute sum and sum of squares
    _sum = tl.zeros([BLOCK], dtype=tl.float32)
    _sum_sq = tl.zeros([BLOCK], dtype=tl.float32)

    for start in range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        # offs indexes into (b, h, w) space: b = offs // (height*width), rem = offs % (height*width)
        hw = height * width
        b = offs // hw
        rem = offs % hw
        h = rem // width
        w = rem % width
        # flat index in x
        flat_idx = (b * num_features + c) * hw + h * width + w
        vals = tl.load(x_ptr + flat_idx, mask=mask, other=0.0).to(tl.float32)
        _sum += vals
        _sum_sq += vals * vals

    total_sum = tl.sum(_sum)
    total_sum_sq = tl.sum(_sum_sq)
    mean = total_sum / total
    var = total_sum_sq / total - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # Pass 2: normalize and apply GELU
    w_c = tl.load(weight_ptr + c).to(tl.float32)
    b_c = tl.load(bias_ptr + c).to(tl.float32)

    for start in range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        hw = height * width
        b = offs // hw
        rem = offs % hw
        h = rem // width
        w = rem % width
        flat_idx = (b * num_features + c) * hw + h * width + w
        vals = tl.load(x_ptr + flat_idx, mask=mask, other=0.0).to(tl.float32)
        normalized = (vals - mean) * rstd * w_c + b_c
        # GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
        gelu = 0.5 * normalized * (1.0 + tl.math.erf(normalized * 0.7071067811865476))
        tl.store(out_ptr + flat_idx, gelu.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_features, eps, momentum):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features=num_features, eps=eps, momentum=momentum)
        self.gelu = nn.GELU()
        self.eps = eps

    def forward(self, x):
        out = torch.empty_like(x)
        batch, num_features, height, width = x.shape
        weight = self.bn.weight
        bias = self.bn.bias
        grid = (num_features,)
        _bn_gelu_kernel_v2[grid](
            x, weight, bias, out,
            batch, num_features, height, width, self.eps,
            BLOCK=1024,
        )
        return out
