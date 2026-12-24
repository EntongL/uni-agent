import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(x, out, batch, seq_len, height, pad_left, pad_right,
                      pad_value, BLOCK_SEQ: tl.constexpr, BLOCK_H: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    # new seq length
    new_seq = seq_len + pad_left + pad_right
    # element index in new sequence for this tile
    s0 = pid_s * BLOCK_SEQ
    s_off = s0 + tl.arange(0, BLOCK_SEQ)
    h_off = tl.arange(0, BLOCK_H)
    # source index in original x
    src_s = s_off - pad_left
    valid = (s_off < new_seq) & (src_s >= 0) & (src_s < seq_len)
    # load from x[pid_b, src_s, h]
    ptr = x + (pid_b * seq_len + src_s) * height + h_off
    vals = tl.load(ptr, mask=valid[:, None], other=pad_value)
    # store to both stack copies: out[0, b, s, h] and out[1, b, s, h]
    # out shape: [2, batch, new_seq, height], contiguous
    plane = batch * new_seq * height
    base = pid_b * new_seq * height + s_off * height + h_off
    mask2 = (s_off < new_seq)[:, None]
    tl.store(out + base, vals, mask=mask2)
    tl.store(out + plane + base, vals, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        batch, seq_len, height = x.shape
        new_seq = seq_len + self.pad_left + self.pad_right
        out = torch.empty((2, batch, new_seq, height), dtype=x.dtype, device=x.device)
        BLOCK_SEQ = 32
        BLOCK_H = 64
        grid = (batch, triton.cdiv(new_seq, BLOCK_SEQ))
        _pad_stack_kernel[grid](
            x, out, batch, seq_len, height,
            self.pad_left, self.pad_right, self.pad_value,
            BLOCK_SEQ=BLOCK_SEQ, BLOCK_H=BLOCK_H,
        )
        return out
