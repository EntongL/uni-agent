import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_fused(x_ptr, out_ptr, count_ptr, min_value, mask_value, total_len, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    if pid == 0:
        total_blocks = (total_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        # Pass 1: compute block sums
        for b in range(0, 32):
            offs = b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            m = offs < total_len
            xv = tl.load(x_ptr + offs, mask=m, other=0.0)
            xc = tl.maximum(xv, min_value)
            s = (xc == mask_value).to(tl.int32)
            tl.store(count_ptr + 1 + b, tl.sum(s))

        # Pass 2: compute prefix and scatter
        running_offset = 0
        for b in range(0, 32):
            block_sum = tl.load(count_ptr + 1 + b)
            offs = b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            m = offs < total_len
            xv = tl.load(x_ptr + offs, mask=m, other=0.0)
            xc = tl.maximum(xv, min_value)
            s = (xc == mask_value)
            s_int = s.to(tl.int32)
            local_cumsum = tl.cumsum(s_int, axis=0)
            out_idx = running_offset + local_cumsum - 1
            tl.store(out_ptr + out_idx, xc, mask=s)
            running_offset += block_sum

        tl.store(count_ptr, running_offset)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        total_len = x.numel()
        device = x.device
        BLOCK_SIZE = 1024
        out = torch.empty(total_len, dtype=x.dtype, device=device)
        count_buf = torch.zeros(33, dtype=torch.int32, device=device)
        _clamp_min_masked_select_fused[(1,)](
            x, out, count_buf, self.min_value, self.mask_value, total_len,
            BLOCK_SIZE=BLOCK_SIZE
        )
        count = count_buf[0].item()
        return out[:count]
