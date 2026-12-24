import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cosine_kernel(x1, x2, out, seq_len, left, right, top, bottom,
                        BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # Original row index in the input (batch * channel)
    # Padded layout: padded_rows = batch * (1 + top + bottom)
    # We process each padded row; but the kernel is launched per padded row.
    # Instead, we launch per original batch-channel row and compute similarity
    # over the padded sequence.
    # Here `row` indexes the input row (batch*channel).
    # Sequence axis is padded: length = seq_len + left + right
    offs = tl.arange(0, BLOCK)
    total = seq_len + left + right
    mask = offs < total
    # For each padded position p in [0, total):
    #   if p < left: value = 0
    #   elif p < left + seq_len: value = x[row, p - left]
    #   else: value = 0
    orig = offs - left
    in_range = (orig >= 0) & (orig < seq_len)
    v1 = tl.load(x1 + row * seq_len + orig, mask=in_range, other=0.0)
    v2 = tl.load(x2 + row * seq_len + orig, mask=in_range, other=0.0)
    dot = tl.sum(v1 * v2)
    n1 = tl.sqrt(tl.sum(v1 * v1))
    n2 = tl.sqrt(tl.sum(v2 * v2))
    denom = n1 * n2
    result = tl.where(denom > 0, dot / denom, 0.0)
    tl.store(out + row, result)


class ModelNew(nn.Module):
    def __init__(self, padding_size, batch_size, sequence_length):
        super().__init__()
        self.pad = padding_size
        self.batch_size = batch_size
        self.sequence_length = sequence_length

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        left, right, top, bottom = self.pad
        # x1, x2 shape: (batch, channel, seq_len) with channel=1
        shape = x1.shape
        seq_len = shape[-1]
        num_rows = x1.numel() // seq_len
        out = torch.empty(num_rows, dtype=x1.dtype, device=x1.device)
        total = seq_len + left + right
        BLOCK = triton.next_power_of_2(total)
        _pad_cosine_kernel[(num_rows,)](
            x1, x2, out, seq_len, left, right, top, bottom,
            BLOCK=BLOCK,
        )
        return out.reshape(shape[:-1])
