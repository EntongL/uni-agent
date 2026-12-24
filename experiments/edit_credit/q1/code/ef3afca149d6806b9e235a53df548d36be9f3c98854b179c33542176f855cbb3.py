import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelude_normalize_kernel(x_ptr, out_ptr, weight_ptr, channels, hw, init_val):
    # Each program handles one batch element (batch index = pid)
    # x shape: (batch, channels, height, width)
    # PReLU: y = x if x > 0 else weight * x
    # Then normalize along dim=1 (channels)
    b = tl.program_id(0)
    # Load the entire batch element: (channels, hw)
    # channels=16, hw=32*32=1024
    # We process in tiles along the flattened (channels * hw) dimension
    # Total elements per batch: channels * hw = 16 * 1024 = 16384
    total = channels * hw
    # Load all elements for this batch element
    # Use a tile approach
    TILE = 16384
    offs = tl.arange(0, TILE)
    mask = offs < total
    x = tl.load(x_ptr + b * total + offs, mask=mask, other=0.0)
    # PReLU
    w = tl.load(weight_ptr)
    y = tl.where(x > 0, x, w * x)
    # Normalize along dim=1 (channels)
    # Reshape to (channels, hw) for normalization along channels
    # Actually, normalize along dim=1 means for each (h,w) position,
    # normalize across channels
    # y shape is (channels * hw), we need to reshape to (channels, hw)
    # and normalize along axis 0
    # Let's do it differently: load as 2D
    # Actually let's just compute: for each (hw) index, sum of y[c, hw]^2 over c
    # Reshape y to (channels, hw)
    y_2d = tl.reshape(y, (channels, hw))
    # sum of squares along channel dim
    ss = tl.sum(y_2d * y_2d, axis=0)  # shape (hw,)
    norm = tl.sqrt(ss)
    # Avoid division by zero
    norm = tl.where(norm == 0, 1, norm)
    result = y_2d / norm
    # Flatten and store
    result_flat = tl.reshape(result, (total,))
    tl.store(out_ptr + b * total + offs, result_flat, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        out = torch.empty_like(x)
        batch = x.shape[0]
        channels = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        _prelude_normalize_kernel[(batch,)](
            x, out, self.prelu.weight, channels, hw, 0.25,
            num_warps=8,
        )
        return out
