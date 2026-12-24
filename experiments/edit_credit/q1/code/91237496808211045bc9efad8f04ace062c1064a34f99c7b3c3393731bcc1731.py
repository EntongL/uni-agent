import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(x_ptr, weight_ptr, out_ptr, channels, hw, init):
    # Each program handles one batch element: channels x hw vector
    batch_idx = tl.program_id(0)
    # Load the full vector for this batch element
    # Shape: (channels, hw) -> flatten to 1D of size channels*hw
    total = channels * hw
    # Load in tiles to handle large sizes
    acc_sum_sq = tl.zeros((), dtype=tl.float32)
    # First pass: compute PReLU and sum of squares
    # We need to store prelu result, then normalize
    # Since total can be large, do two passes
    # Pass 1: compute prelu values and sum of squares
    for off in range(0, total, 1024):
        idx = off + tl.arange(0, 1024)
        mask = idx < total
        # idx maps to (channel, spatial) where channel = idx // hw
        vals = tl.load(x_ptr + batch_idx * total + idx, mask=mask, other=0.0)
        # PReLU: x if x > 0 else weight * x
        # weight is scalar (num_parameters=1)
        w = tl.load(weight_ptr)
        prelu = tl.where(vals > 0, vals, w * vals)
        acc_sum_sq += tl.sum(prelu * prelu)
    # Compute norm
    norm = tl.sqrt(acc_sum_sq)
    # Pass 2: write normalized values
    for off in range(0, total, 1024):
        idx = off + tl.arange(0, 1024)
        mask = idx < total
        vals = tl.load(x_ptr + batch_idx * total + idx, mask=mask, other=0.0)
        w = tl.load(weight_ptr)
        prelu = tl.where(vals > 0, vals, w * vals)
        result = prelu / norm
        tl.store(out_ptr + batch_idx * total + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        self.weight = torch.full((num_parameters,), init, dtype=torch.float32)

    def forward(self, x):
        out = torch.empty_like(x)
        channels = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        total = channels * hw
        grid = (x.shape[0],)
        _prelu_normalize_kernel[grid](x, self.weight, out, channels, hw, self.init)
        return out
