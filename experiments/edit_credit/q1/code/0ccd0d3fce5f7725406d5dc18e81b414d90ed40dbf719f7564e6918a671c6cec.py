import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(x_ptr, weight_ptr, out_ptr,
                            channels, hw, batch_size,
                            BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    # Each program handles one batch element: all channels x hw
    # x shape: (batch, channels, height, width)
    # For each batch, we have channels * hw elements
    # PReLU: y = x if x > 0 else weight * x
    # Then normalize along dim=1 (channels)
    base = b * channels * hw
    # Load all elements for this batch
    # We need to process channels * hw elements
    # channels=16, hw=1024, so 16384 elements per batch
    # Load in tiles
    total = channels * hw
    # Load the full batch data
    # Use a loop to load in tiles of BLOCK_HW
    # First pass: apply PReLU and compute sum of squares
    sum_sq = tl.zeros((), dtype=tl.float32)
    # Store prelu result temporarily - we need two passes
    # Pass 1: compute sum of squares after PReLU
    for offset in range(0, total, BLOCK_HW):
        idx = offset + tl.arange(0, BLOCK_HW)
        mask = idx < total
        x = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        w = tl.load(weight_ptr + 0)
        y = tl.where(x > 0, x, w * x).to(tl.float32)
        sum_sq += tl.sum(y * y)
    # Compute normalization factor
    norm = tl.rsqrt(sum_sq)
    # Pass 2: apply PReLU and normalize
    for offset in range(0, total, BLOCK_HW):
        idx = offset + tl.arange(0, BLOCK_HW)
        mask = idx < total
        x = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        w = tl.load(weight_ptr + 0)
        y = tl.where(x > 0, x, w * x).to(tl.float32)
        y = y * norm
        tl.store(out_ptr + base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        self.weight = torch.full((num_parameters,), init, dtype=torch.float32)

    def forward(self, x):
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        hw = height * width
        out = torch.empty_like(x)
        _prelu_normalize_kernel[(batch_size,)](
            x, self.weight, out,
            channels, hw, batch_size,
            BLOCK_HW=4096,
        )
        return out
