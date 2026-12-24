import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(x_ptr, out_ptr, count_ptr, min_value, mask_value, total_len, BLOCK_SIZE: tl.constexpr):
    # Single program handles the entire small tensor
    # Load, clamp, check mask, compact store
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < total_len
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x_clamped = tl.maximum(x, min_value)
    sel = (x_clamped == mask_value)
    # Compute output index via cumsum
    sel_int = sel.to(tl.int32)
    cumsum = tl.cumsum(sel_int, axis=0)
    out_idx = cumsum - 1
    total_count = tl.sum(sel_int)
    tl.store(count_ptr, total_count)
    tl.store(out_ptr + out_idx, x_clamped, mask=sel)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        total_len = x.numel()
        device = x.device
        # After clamp_min to min_value, values equal to mask_value are selected
        # Allocate max possible output and count buffer
        out = torch.empty(total_len, dtype=x.dtype, device=device)
        count_buf = torch.empty(1, dtype=torch.int32, device=device)
        BLOCK_SIZE = 32768
        _clamp_min_masked_select_kernel[(1,)](
            x, out, count_buf, self.min_value, self.mask_value, total_len,
            BLOCK_SIZE=BLOCK_SIZE
        )
        count = count_buf.item()
        return out[:count]
