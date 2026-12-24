import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _is_nan_f32(v):
    b = v.to(tl.int32, bitcast=True)
    return (b & 0x7FFFFFFF) > 0x7F800000


@triton.jit
def _sum_nan_to_num_kernel(x_ptr, out_ptr, channels, hw, BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    base = x_ptr + b * channels * hw
    total = tl.zeros((), dtype=tl.float32)
    for c in range(channels):
        acc = tl.zeros((BLOCK_HW,), dtype=tl.float32)
        for off in range(0, hw, BLOCK_HW):
            idx = off + tl.arange(0, BLOCK_HW)
            mask = idx < hw
            vals = tl.load(base + c * hw + idx, mask=mask, other=0.0)
            vals = tl.where(_is_nan_f32(vals), 0.0, vals)
            acc += vals
        total += tl.sum(acc)
    # nan_to_num: nan->0, posinf->max, neginf->min
    max_f = 3.4028234663852886e38
    min_f = -3.4028234663852886e38
    result = tl.where(_is_nan_f32(total), 0.0, total)
    result = tl.where(result > 0, tl.minimum(result, max_f), result)
    result = tl.where(result < 0, tl.maximum(result, min_f), result)
    tl.store(out_ptr + b, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        channels = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        out = torch.empty((batch_size, 1, 1, 1), device=x.device, dtype=torch.float32)
        BLOCK_HW = 1024
        _sum_nan_to_num_kernel[(batch_size,)](x, out, channels, hw, BLOCK_HW=BLOCK_HW)
        return out
