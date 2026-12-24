import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    x_ptr, out_ptr,
    batch, seq, height,
    pad_left, pad_right, pad_value,
    BLOCK: tl.constexpr,
):
    # out shape: (batch, 2, seq + pad_left + pad_right, height)
    out_seq = seq + pad_left + pad_right
    total = batch * 2 * out_seq * height
    pid = tl.program_id(0)
    # grid of programs; loop tiles with tl.num_programs(0)
    num_prog = tl.num_programs(0)
    n = total // BLOCK
    for i in range(pid, n, num_prog):
        idx = i * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        # decompose idx: (b, s2, oseq, h)
        rem = idx // height
        h = idx - rem * height
        oseq = rem % out_seq
        rem2 = rem // out_seq
        s2 = rem2 % 2
        b = rem2 // 2
        # source position in x: oseq - pad_left
        src = oseq - pad_left
        valid = mask & (src >= 0) & (src < seq)
        # x layout: (batch, seq, height)
        src_idx = (b * seq + src) * height + h
        vals = tl.load(x_ptr + src_idx, mask=valid, other=0.0)
        vals = tl.where(valid, vals, pad_value)
        out_idx = ((b * 2 + s2) * out_seq + oseq) * height + h
        tl.store(out_ptr + out_idx, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        batch, seq, height = x.shape
        out_seq = seq + self.pad_left + self.pad_right
        out = torch.empty((batch, 2, out_seq, height), dtype=x.dtype, device=x.device)
        total = batch * 2 * out_seq * height
        BLOCK = 4096
        grid = (1,)
        _pad_stack_kernel[grid](
            x, out, batch, seq, height,
            self.pad_left, self.pad_right, self.pad_value,
            BLOCK=BLOCK,
        )
        return out
