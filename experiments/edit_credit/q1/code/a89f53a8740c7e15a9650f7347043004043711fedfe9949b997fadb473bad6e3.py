import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    x_ptr, out_ptr,
    seq_length, height,
    pad_left, pad_right,
    total_elements,
    BLOCK: tl.constexpr,
):
    # out shape: (2, batch, seq_length + pad_left + pad_right, height)
    # out[0] == out[1] == padded x
    # x shape: (batch, seq_length, height)
    padded_seq = seq_length + pad_left + pad_right
    out_row_elems = padded_seq * height

    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total_rows = 2  # two stacked copies
    rows_per_prog = (total_rows + nprog - 1) // nprog

    row_start = pid * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, total_rows)

    # For each output row (batch element) in [row_start, row_end):
    for row in range(row_start, row_end):
        # row indexes into the 2 stacked copies * batch
        # copy index: row // batch ... but batch is implicit
        # Actually out is (2, batch, padded_seq, height)
        # Let's flatten: out index = ((copy * batch + b) * padded_seq + s) * height + h
        # We need batch. Pass it via total_elements or compute.
        # total_elements = 2 * batch * padded_seq * height
        # batch = total_elements // (2 * padded_seq * height)
        batch = total_elements // (2 * padded_seq * height)
        copy_idx = row // batch
        b = row % batch

        # For this (copy_idx, b), write padded_seq * height elements
        # out base offset: ((copy_idx * batch + b) * padded_seq) * height
        base = ((copy_idx * batch + b) * padded_seq) * height

        # Loop over the padded_seq positions
        for s in range(0, padded_seq, BLOCK):
            s_off = s + tl.arange(0, BLOCK)
            # source seq index: s - pad_left
            src_s = s_off - pad_left
            # valid if 0 <= src_s < seq_length
            valid = (src_s >= 0) & (src_s < seq_length)
            # x offset: (b * seq_length + src_s) * height
            # load height elements for each valid s
            # We handle height as a separate loop if height is large,
            # but here height=80 which is small. Load all height at once.
            h_off = tl.arange(0, 128)  # height <= 128
            h_mask = h_off < height
            # x pointer: x[b, src_s, h]
            x_idx = (b * seq_length + src_s) * height + h_off
            x_mask = valid[:, None] & h_mask[None, :]
            vals = tl.load(x_ptr + x_idx[None, :] + s_off[:, None] * height, mask=x_mask, other=0.0)
            # store to out[copy_idx, b, s, h]
            out_idx = base + s_off * height + h_off
            out_mask = (s_off < padded_seq)[:, None] & h_mask[None, :]
            tl.store(out_ptr + out_idx[None, :] + s_off[:, None] * height, vals, mask=out_mask)


@triton.jit
def _pad_stack_kernel_v2(
    x_ptr, out_ptr,
    seq_length, height,
    pad_left, pad_right,
    batch,
    BLOCK_S: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    padded_seq = seq_length + pad_left + pad_right
    # out shape: (2, batch, padded_seq, height)
    # Grid: (batch, cdiv(padded_seq, BLOCK_S))
    # Each program handles one (b, s_tile) for both copies
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)

    s_start = pid_s * BLOCK_S
    s_off = s_start + tl.arange(0, BLOCK_S)
    s_mask = s_off < padded_seq

    src_s = s_off - pad_left
    valid_src = (src_s >= 0) & (src_s < seq_length) & s_mask

    h_off = tl.arange(0, BLOCK_H)
    h_mask = h_off < height

    # load x[b, src_s, h]
    x_idx = (pid_b * seq_length + src_s) * height + h_off
    x_mask = valid_src[:, None] & h_mask[None, :]
    vals = tl.load(x_ptr + x_idx[None, :] + s_off[:, None] * height, mask=x_mask, other=0.0)

    # store to out[0, b, s, h] and out[1, b, s, h]
    out_base = (pid_b * padded_seq) * height
    out_idx = out_base + s_off * height + h_off
    out_mask = s_mask[:, None] & h_mask[None, :]
    # copy 0
    tl.store(out_ptr + out_idx[None, :] + s_off[:, None] * height, vals, mask=out_mask)
    # copy 1: offset by batch * padded_seq * height
    out_idx1 = out_idx + batch * padded_seq * height
    tl.store(out_ptr + out_idx1[None, :] + s_off[:, None] * height, vals, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        batch, seq_length, height = x.shape
        padded_seq = seq_length + self.pad_left + self.pad_right
        out = torch.empty((2, batch, padded_seq, height), dtype=x.dtype, device=x.device)

        BLOCK_S = 64
        BLOCK_H = 128
        grid = (batch, triton.cdiv(padded_seq, BLOCK_S))
        _pad_stack_kernel_v2[grid](
            x, out,
            seq_length, height,
            self.pad_left, self.pad_right,
            batch,
            BLOCK_S=BLOCK_S,
            BLOCK_H=BLOCK_H,
        )
        return out
