import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    x_ptr, out_ptr,
    seq_length, height,
    pad_left, pad_right, pad_value,
    BLOCK_SEQ: tl.constexpr, BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    seq_per_row = seq_length + pad_left + pad_right
    # total rows in output = 2 * batch ; each row is (seq_per_row, height)
    # flatten over (batch, seq) of the padded tensor
    total = 2 * seq_per_row * height
    # process tiles of BLOCK_SEQ * BLOCK_H
    rows = seq_per_row
    # number of (row, h-tile) blocks
    h_tiles = tl.cdiv(height, BLOCK_H)
    total_blocks = rows * h_tiles
    # loop over batches and the two stack copies
    # We'll just iterate over global linear index space
    # Simpler: treat output as [2, batch, seq_per_row, height]
    # pid maps to a (copy, batch, seq_tile, h_tile)
    # Use a flat loop with num_programs
    num_prog = tl.num_programs(0)
    for base in range(pid * BLOCK_SEQ, total, num_prog * BLOCK_SEQ):
        # base is a linear offset into the padded+stacked tensor of shape
        # [2, batch, seq_per_row, height]; but we don't know batch here.
        # Instead, reinterpret: output shape [2, batch, seq_per_row, height]
        # total elements = 2 * batch * seq_per_row * height
        # We'll handle it differently below.
        pass


@triton.jit
def _pad_stack_kernel2(
    x_ptr, out_ptr,
    batch, seq_length, height,
    pad_left, pad_right, pad_value,
    BLOCK: tl.constexpr,
):
    # Output shape: [2, batch, seq_length + pad_left + pad_right, height]
    # We flatten the last two dims (padded_seq, height) into one dim of size P*H
    # and the first two dims (2, batch) into one dim of size 2*batch
    # Total elements = 2 * batch * P * H
    # Each program handles a chunk of the flattened output.
    padded_seq = seq_length + pad_left + pad_right
    ph = padded_seq * height
    total = 2 * batch * ph

    num_prog = tl.num_programs(0)
    for start in range(0, total, num_prog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        # decompose linear index
        # idx = ((copy * batch + b) * ph + s * height + h)
        # where copy in [0,2), b in [0,batch), s in [0,padded_seq), h in [0,height)
        rem = offs % ph
        row = offs // ph  # copy * batch + b
        s = rem // height
        h = rem % height
        # source seq index: s - pad_left, valid if 0 <= s-pad_left < seq_length
        src_s = s - pad_left
        valid = mask & (src_s >= 0) & (src_s < seq_length)
        # x shape [batch, seq_length, height], flatten to [batch, seq_length*height]
        # source linear index = b * (seq_length * height) + src_s * height + h
        b = row % batch
        src_idx = b * (seq_length * height) + src_s * height + h
        val = tl.load(x_ptr + src_idx, mask=valid, other=0.0)
        val = tl.where(valid, val, pad_value)
        tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        batch, seq_length, height = x.shape
        padded_seq = seq_length + self.pad_left + self.pad_right
        out = torch.empty((2, batch, padded_seq, height), device=x.device, dtype=x.dtype)
        total = 2 * batch * padded_seq * height
        BLOCK = 1024
        grid = (min(256, tl.cdiv(total, BLOCK)),)
        _pad_stack_kernel2[grid](
            x, out,
            batch, seq_length, height,
            self.pad_left, self.pad_right, self.pad_value,
            BLOCK=BLOCK,
        )
        return out
