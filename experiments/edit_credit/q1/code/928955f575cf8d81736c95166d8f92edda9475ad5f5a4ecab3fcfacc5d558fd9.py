import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cosine_kernel(
    x1_ptr, x2_ptr, out_ptr,
    batch, seq_len, last_out,
    d2_left, d2_right,
    BLOCK: tl.constexpr,
):
    # Reference: F.pad(x,(1,2,1,2)) on (batch,1,seq_len) -> (batch,4,seq_len+3)
    # pad order for 3D 4-tuple: (last_left, last_right, mid_left, mid_right)
    # so dim2 (last) padded by (d2_left, d2_right); dim1 padded by (1,2).
    # cosine over dim=1 (the padded middle axis, length 4). Only the original
    # row (mid index 1) is nonzero. Result for (b, d2):
    #   sim = x1[b, d2_left + i] * x2[b, d2_left + i] / (|x1[b]| * |x2[b]|)
    # for d2 in [d2_left, d2_left+seq_len), else 0.
    b = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < seq_len
    x1 = tl.load(x1_ptr + b * seq_len + cols, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x2_ptr + b * seq_len + cols, mask=mask, other=0.0).to(tl.float32)
    num = tl.sum(x1 * x2, axis=0)
    denom = tl.sqrt(tl.sum(x1 * x1, axis=0) * tl.sum(x2 * x2, axis=0))
    denom = tl.maximum(denom, 1e-12)
    sim = num / denom

    # write out (batch, last_out); valid d2 in [d2_left, d2_left+seq_len)
    d2 = d2_left + cols
    out_mask = (d2 >= d2_left) & (d2 < d2_left + seq_len) & (cols < seq_len)
    tl.store(out_ptr + b * last_out + d2, sim, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, batch_size, sequence_length):
        super().__init__()
        self.pad = padding_size
        self.batch_size = batch_size
        self.sequence_length = sequence_length

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        # (last_left, last_right, mid_left, mid_right)
        d2_left, d2_right, mid_left, mid_right = self.pad
        seq_len = self.sequence_length
        batch = self.batch_size
        last_out = seq_len + d2_left + d2_right
        out = torch.zeros(batch, last_out, device=x1.device, dtype=torch.float32)
        x1c = x1.contiguous()
        x2c = x2.contiguous()
        BLOCK = 128
        grid = (batch,)
        _pad_cosine_kernel[grid](
            x1c, x2c, out,
            batch, seq_len, last_out,
            d2_left, d2_right,
            BLOCK=BLOCK,
        )
        return out
