import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_leaky_relu_kernel(
    x_ptr,
    indices_ptr,
    out_ptr,
    batch_size,
    num_features,
    height,
    width,
    num_indices,
    negative_slope,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Each program handles one (batch, index) pair over the height*width plane.
    b = pid // num_indices
    idx = pid % num_indices
    feat = tl.load(indices_ptr + idx)

    plane = height * width
    for start in range(0, plane, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < plane
        h = offs // width
        w = offs % width
        # x layout: [batch, num_features, height, width]
        addr = ((b * num_features + feat) * height + h) * width + w
        val = tl.load(x_ptr + addr, mask=mask, other=0.0)
        res = tl.where(val > 0, val, negative_slope * val)
        out_addr = ((b * num_indices + idx) * height + h) * width + w
        tl.store(out_ptr + out_addr, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, negative_slope, dim, indices):
        super().__init__()
        self.negative_slope = negative_slope
        self.dim = dim
        self.register_buffer("indices", torch.tensor(indices, dtype=torch.long))

    def forward(self, x):
        x = x.contiguous()
        batch_size, num_features, height, width = x.shape
        num_indices = self.indices.shape[0]
        out = torch.empty(
            (batch_size, num_indices, height, width),
            dtype=x.dtype,
            device=x.device,
        )
        plane = height * width
        BLOCK = 1024
        grid = (batch_size * num_indices,)
        _index_select_leaky_relu_kernel[grid](
            x,
            self.indices,
            out,
            batch_size,
            num_features,
            height,
            width,
            num_indices,
            self.negative_slope,
            BLOCK=BLOCK,
        )
        return out
