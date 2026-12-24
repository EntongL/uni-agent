import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cosine_kernel(
    x1_ptr, x2_ptr, out_ptr,
    batch, seq_len, mid_in, mid_out, last_out,
    mid_left, mid_right, last_left, last_right,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    # reduce over the middle (dim1) axis of length mid_out
    acc_num = tl.zeros([BLOCK], dtype=tl.float32)
    acc_x1sq = tl.zeros([BLOCK], dtype=tl.float32)
    acc_x2sq = tl.zeros([BLOCK], dtype=tl.float32)

    for start in range(0, mid_out, BLOCK):
        m = start + tl.arange(0, BLOCK)
        m_mask = m < mid_out
        # map padded middle index back to original seq index
        sm = m - mid_left
        in_mask = m_mask & (sm >= 0) & (sm < seq_len)
        # x1 layout: (batch, 1, seq_len); element (b, 0, sm)
        x1 = tl.load(x1_ptr + b * seq_len + sm, mask=in_mask, other=0.0).to(tl.float32)
        x2 = tl.load(x2_ptr + b * seq_len + sm, mask=in_mask, other=0.0).to(tl.float32)
        acc_num += x1 * x2
        acc_x1sq += x1 * x1
        acc_x2sq += x2 * x2

    num = tl.sum(acc_num, axis=0)
    denom = tl.sqrt(tl.sum(acc_x1sq, axis=0) * tl.sum(acc_x2sq, axis=0))
    denom = tl.maximum(denom, 1e-12)
    sim = num / denom

    # write to out (batch, last_out) at [b, last]
    for l in range(0, last_out):
        tl.store(out_ptr + b * last_out + l, sim)


class ModelNew(nn.Module):
    def __init__(self, padding_size, batch_size, sequence_length):
        super().__init__()
        self.pad = padding_size
        self.batch_size = batch_size
        self.sequence_length = sequence_length

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        # PyTorch F.pad on 3D with 4-tuple pads last two dims:
        # (last_left, last_right, mid_left, mid_right)
        last_left, last_right, mid_left, mid_right = self.pad
        seq_len = self.sequence_length
        batch = self.batch_size
        mid_in = 1
        mid_out = mid_in + mid_left + mid_right
        last_out = seq_len + last_left + last_right
        out = torch.empty(batch, last_out, device=x1.device, dtype=torch.float32)
        x1c = x1.contiguous()
        x2c = x2.contiguous()
        BLOCK = 128
        grid = (batch,)
        _pad_cosine_kernel[grid](
            x1c, x2c, out,
            batch, seq_len, mid_in, mid_out, last_out,
            mid_left, mid_right, last_left, last_right,
            BLOCK=BLOCK,
        )
        return out
