import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelude_normalize_kernel(x_ptr, weight_ptr, out_ptr, channels, hw, BLOCK_HW: tl.constexpr):
    # Each program handles one batch element: channels x hw vector
    batch_idx = tl.program_id(0)
    base = x_ptr + batch_idx * channels * hw
    # Load full vector (channels * hw elements)
    # channels=16, hw=1024, total=16384 elements
    total = channels * hw
    # Load in tiles
    acc_sum_sq = tl.zeros((), dtype=tl.float32)
    # First pass: apply PReLU and compute sum of squares
    # PReLU: x if x > 0 else weight * x
    for off in range(0, total, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < total
        x = tl.load(base + idx, mask=mask, other=0.0)
        w = tl.load(weight_ptr)
        y = tl.where(x > 0, x, w * x)
        acc_sum_sq += tl.sum(y * y)
    norm = tl.sqrt(acc_sum_sq)
    # Second pass: write normalized result
    for off in range(0, total, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < total
        x = tl.load(base + idx, mask=mask, other=0.0)
        w = tl.load(weight_ptr)
        y = tl.where(x > 0, x, w * x)
        y = y / norm
        tl.store(out_ptr + batch_idx * total + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.weight = nn.Parameter(torch.full((num_parameters,), init, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        channels = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        _prelude_normalize_kernel[(batch_size,)](
            x, self.weight, out, channels, hw,
            BLOCK_HW=1024,
        )
        return out
