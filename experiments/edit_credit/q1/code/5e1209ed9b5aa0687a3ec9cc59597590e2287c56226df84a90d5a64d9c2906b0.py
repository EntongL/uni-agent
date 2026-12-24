import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(x_ptr, out_ptr, channels, hw, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * channels * hw
    total = channels * hw
    best_val = -float('inf')
    best_idx = 0
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        vals = tl.load(base + idx, mask=mask, other=-float('inf'))
        silu_vals = vals * tl.sigmoid(vals)
        block_max = tl.max(silu_vals)
        if block_max > best_val:
            is_max = silu_vals == block_max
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
