import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cosine_similarity_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    batch,
    channels,
    seq_len,
    pad_left,
    pad_right,
    pad_top,
    pad_bottom,
    out_batch,
    out_channels,
    out_seq_len,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    if b >= batch or c >= channels:
        return

    out_off = b * (out_channels * out_seq_len) + c * out_seq_len

    dot_sum = tl.zeros([1], dtype=tl.float32)
    norm1 = tl.zeros([1], dtype=tl.float32)
    norm2 = tl.zeros([1], dtype=tl.float32)

    for j in range(seq_len):
        x1v = tl.load(x1_ptr + b * (channels * seq_len) + c * seq_len + j).to(tl.float32)
        x2v = tl.load(x2_ptr + b * (channels * seq_len) + c * seq_len + j).to(tl.float32)
        dot_sum += x1v * x2v
        norm1 += x1v * x1v
        norm2 += x2v * x2v

    denom = tl.sqrt(norm1) * tl.sqrt(norm2)
    denom = tl.where(denom == 0.0, 1.0, denom)
    result = dot_sum / denom

    for j in range(out_seq_len):
        if (j < pad_left) or (j >= (pad_left + seq_len)):
            val = tl.zeros([1], dtype=tl.float32)
        elif (j - pad_left) == 0:
            val = result
        else:
            val = tl.zeros([1], dtype=tl.float32)
        tl.store(out_ptr + out_off + j, val.to(out_ptr.dtype.element_ty))


def _launch(x1, x2, out, batch, channels, seq_len, pad_left, pad_right, pad_top, pad_bottom):
    grid = (batch, channels)
    _pad_cosine_similarity_kernel[grid](
        x1,
        x2,
        out,
        batch,
        channels,
        seq_len,
        pad_left,
        pad_right,
        pad_top,
        pad_bottom,
        out.shape[0],
        out.shape[1],
        out.shape[2],
    )


class ModelNew(nn.Module):
    def __init__(self, padding_size, batch_size, sequence_length):
        super().__init__()
        self.pad = padding_size
        self.batch_size = batch_size
        self.sequence_length = sequence_length

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        pad_left, pad_right, pad_top, pad_bottom = self.pad
        batch = x1.shape[0]
        channels = x1.shape[1]
        seq_len = x1.shape[2]

        out_batch = batch + pad_top + pad_bottom
        out_channels = channels + pad_left + pad_right
        out_seq_len = seq_len + pad_left + pad_right

        out = torch.empty((out_batch, out_channels, out_seq_len), device=x1.device, dtype=x1.dtype)

        # Non-target batch/channel rows are all zeros (pad contributions).
        # The kernel only writes target rows, so fill the rest with zeros.
        out.zero_()

        _launch(x1, x2, out, batch, channels, seq_len, pad_left, pad_right, pad_top, pad_bottom)
        return out
