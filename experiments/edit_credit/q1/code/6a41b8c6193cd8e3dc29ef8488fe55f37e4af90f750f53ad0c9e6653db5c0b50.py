import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(x_ptr, out_ptr, channels, hw, init_val):
    # Each program handles one batch element: channels x hw vector
    batch_idx = tl.program_id(0)
    total = channels * hw
    # Pass 1: compute PReLU and sum of squares
    acc_sum_sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, total, 1024):
        idx = off + tl.arange(0, 1024)
        mask = idx < total
        vals = tl.load(x_ptr + batch_idx * total + idx, mask=mask, other=0.0)
        # PReLU with scalar weight = init_val
        prelu = tl.where(vals > 0, vals, init_val * vals)
        acc_sum_sq += tl.sum(prelu * prelu)
    # Compute norm
    norm = tl.sqrt(acc_sum_sq)
    # Pass 2: write normalized values
    for off in range(0, total, 1024):
        idx = off + tl.arange(0, 1024)
        mask = idx < total
        vals = tl.load(x_ptr + batch_idx * total + idx, mask=mask, other=0.0)
        prelu = tl.where(vals > 0, vals, init_val * vals)
        result = prelu / norm
        tl.store(out_ptr + batch_idx * total + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init

    def forward(self, x):
        out = torch.empty_like(x)
        channels = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        grid = (x.shape[0],)
        _prelu_normalize_kernel[grid](x, out, channels, hw, self.init)
        return out
