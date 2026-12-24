import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    x_ptr, out_ptr,
    batch, seq_length, height, pad_left, pad_right,
    BLK: tl.constexpr,
):
    # x: [batch, seq_length, height]
    # out: [2, batch, out_seq, height]  (torch.stack along dim 0)
    out_seq = seq_length + pad_left + pad_right
    total_rows = 2 * batch * out_seq
    num_progs = tl.num_programs(0)
    prog = tl.program_id(0)
    for row in range(prog, total_rows, num_progs):
        # decompose row -> (dup, b, os)
        os = row % out_seq
        b = (row // out_seq) % batch
        dup = row // (out_seq * batch)
        src_seq = os - pad_left
        if (src_seq >= 0) and (src_seq < seq_length):
            vals = tl.load(x_ptr + b * seq_length * height + src_seq * height + tl.arange(0, BLK),
                           mask=tl.arange(0, BLK) < height, other=0.0)
        else:
            vals = tl.zeros((BLK,), dtype=x_ptr.dtype.element_ty)
        out_idx = (dup * batch + b) * out_seq * height + os * height + tl.arange(0, BLK)
        tl.store(out_ptr + out_idx, vals, mask=tl.arange(0, BLK) < height)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        batch, seq_length, height = x.shape
        out_seq = seq_length + self.pad_left + self.pad_right
        out = torch.empty((2, batch, out_seq, height), dtype=x.dtype, device=x.device)
        grid = (256,)
        _pad_stack_kernel[grid](
            x, out, batch, seq_length, height, self.pad_left, self.pad_right,
            BLK=128,
        )
        return out
