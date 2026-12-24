import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(x_ptr, out_ptr, channels, hw, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * channels * hw
    # load entire row (channels * hw elements)
    # channels=3, hw=1024, so total = 3072 elements
    total = channels * hw
    # load in blocks
    best_val = tl.full([1], float('-inf'), dtype=tl.float32)
    best_idx = tl.full([1], 0, dtype=tl.int32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        vals = tl.load(base + idx, mask=mask, other=float('-inf'))
        # silu: x * sigmoid(x)
        silu_vals = vals * tl.sigmoid(vals)
        # find max in this block
        block_max = tl.max(silu_vals)
        if block_max > best_val:
            # find index of max within this block
            # argmax: first occurrence
            is_max = silu_vals == block_max
            # get the first index where is_max is true
            local_idx = tl.min(tl.where(is_max, idx, total))
            best_val = block_max
            best_idx = local_idx
    tl.store(out_ptr + row, best_idx)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        channels = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        out = torch.empty(batch_size, dtype=torch.int64, device=x.device)
        _silu_argmax_kernel[(batch_size,)](x, out, channels, hw, BLOCK=1024)
        return out
