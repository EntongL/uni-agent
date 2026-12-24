import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_leaky_relu_kernel(
    x_ptr, indices_ptr, out_ptr,
    batch_size, height, width, num_indices,
    negative_slope,
    BLOCK_HW: tl.constexpr,
):
    # Each program handles one (batch, index) pair.
    # x shape: (batch_size, num_features, height, width)
    # dim = 1, so we select along num_features.
    # out shape: (batch_size, num_indices, height, width)
    b = tl.program_id(0)
    idx = tl.program_id(1)

    feature_idx = tl.load(indices_ptr + idx)

    # x offset for (b, feature_idx, h, w): b * num_features * height * width
    # but we don't know num_features here; pass it via stride.
    # Actually x is (batch_size, num_features, height, width), contiguous.
    # stride for batch = num_features * height * width
    # stride for feature = height * width
    # We need num_features to compute batch stride. Pass it as a param.
    # Let's restructure: pass batch_stride and feature_stride.
    # For now, compute: x[b, feature_idx, h, w]
    # = x_ptr + b * batch_stride + feature_idx * hw + h * width + w
    # where batch_stride = num_features * height * width, hw = height * width

    # We'll load the full (height, width) plane for this (b, feature_idx)
    # and apply leaky relu, then store.
    hw = height * width

    # Load in blocks
    for hw_offset in range(0, hw, BLOCK_HW):
        hw_idx = hw_offset + tl.arange(0, BLOCK_HW)
        mask = hw_idx < hw
        # x index: b * batch_stride + feature_idx * hw + hw_idx
        # batch_stride = num_features * height * width, but we can compute
        # x[b, f, h, w] = ((b * num_features + f) * height + h) * width + w
        # = b * num_features * height * width + f * height * width + h * width + w
        # We need num_features. Let's pass it.
        # Actually, let's just pass the batch_stride directly.
        pass


@triton.jit
def _index_select_leaky_relu_kernel_v2(
    x_ptr, indices_ptr, out_ptr,
    batch_size, num_features, height, width, num_indices,
    negative_slope,
    BLOCK_HW: tl.constexpr,
):
    b = tl.program_id(0)
    idx = tl.program_id(1)

    feature_idx = tl.load(indices_ptr + idx)
    hw = height * width

    for hw_offset in range(0, hw, BLOCK_HW):
        hw_idx = hw_offset + tl.arange(0, BLOCK_HW)
        mask = hw_idx < hw
        # x[b, feature_idx, h, w] where h = hw_idx // width, w = hw_idx % width
        # linear index in x: (b * num_features + feature_idx) * hw + hw_idx
        x_val = tl.load(x_ptr + (b * num_features + feature_idx) * hw + hw_idx,
                        mask=mask, other=0.0)
        # leaky relu
        result = tl.where(x_val > 0, x_val, negative_slope * x_val)
        # out[b, idx, h, w] linear: (b * num_indices + idx) * hw + hw_idx
        tl.store(out_ptr + (b * num_indices + idx) * hw + hw_idx, result,
                 mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, negative_slope, dim, indices):
        super().__init__()
        self.negative_slope = negative_slope
        self.dim = dim
        self.register_buffer("indices", torch.tensor(indices, dtype=torch.long))

    def forward(self, x):
        batch_size, num_features, height, width = x.shape
        num_indices = self.indices.shape[0]
        out = torch.empty((batch_size, num_indices, height, width),
                          dtype=x.dtype, device=x.device)
        hw = height * width
        BLOCK_HW = 256
        grid = (batch_size, num_indices)
        _index_select_leaky_relu_kernel_v2[grid](
            x, self.indices, out,
            batch_size, num_features, height, width, num_indices,
            self.negative_slope,
            BLOCK_HW=BLOCK_HW,
        )
        return out
