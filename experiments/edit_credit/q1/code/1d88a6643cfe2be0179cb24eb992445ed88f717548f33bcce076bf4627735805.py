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
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    if b >= batch or c >= channels:
        return

    dot_sum = 0.0
    norm1 = 0.0
    norm2 = 0.0

    for j in range(seq_len):
        x1v = tl.load(x1_ptr + b * (channels * seq_len) + c * seq_len + j).to(tl.float32)
        x2v = tl.load(x2_ptr + b * (channels * seq_len) + c * seq_len + j).to(tl.float32)
        dot_sum += x1v * x2v
        norm1 += x1v * x1v
        norm2 += x2v * x2v

    denom = tl.sqrt(norm1) * tl.sqrt(norm2)
    denom = tl.where(denom == 0.0, 1.0, denom)
    result = dot_sum / denom

    out_off = b * (channels * seq_len) + c * seq_len
    tl.store(out_ptr + out_off, result.to(out_ptr.dtype.element_ty))


def _launch(x1, x2, out, batch, channels, seq_len):
    grid = (batch, channels)
    _pad_cosine_similarity_kernel[grid](
        x1,
        x2,
        out,
        batch,
        channels,
        seq_len,
        0,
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

        out = torch.zeros((out_batch, out_channels, out_seq_len), device=x1.device, dtype=x1.dtype)

        _launch(x1, x2, out, batch, channels, seq_len)
        return out
