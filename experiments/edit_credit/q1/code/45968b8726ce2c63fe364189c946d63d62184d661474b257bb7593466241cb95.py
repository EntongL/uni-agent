import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cosine_similarity_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    seq_len,
    pad_left,
    out_seq_len,
):
    b = tl.program_id(0)

    for j in range(out_seq_len):
        idx = j - pad_left
        if (idx < 0) or (idx >= seq_len):
            val = 0.0
        else:
            a = tl.load(x1_ptr + b * seq_len + idx).to(tl.float32)
            c = tl.load(x2_ptr + b * seq_len + idx).to(tl.float32)
            denom = tl.abs(a) * tl.abs(c)
            denom = tl.where(denom == 0.0, 1.0, denom)
            val = (a * c) / denom
        tl.store(out_ptr + b * out_seq_len + j, val.to(out_ptr.dtype.element_ty))


def _launch(x1, x2, out, seq_len, pad_left, out_seq_len):
    batch = x1.shape[0]
    grid = (batch,)
    _pad_cosine_similarity_kernel[grid](
        x1,
        x2,
        out,
        seq_len,
        pad_left,
        out_seq_len,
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
        seq_len = x1.shape[2]

        out_seq_len = seq_len + pad_left + pad_right

        out = torch.empty((batch, out_seq_len), device=x1.device, dtype=x1.dtype)

        _launch(x1, x2, out, seq_len, pad_left, out_seq_len)
        return out
