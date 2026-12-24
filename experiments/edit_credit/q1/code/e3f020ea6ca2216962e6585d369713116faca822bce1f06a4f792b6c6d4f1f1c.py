import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cosine_kernel(
    x1, x2, out,
    seq_len,
    pad_left, pad_right,   # padding on dim -1 (sequence)
    out_len,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    # Padded sequence length
    padded_seq = seq_len + pad_left + pad_right

    for j0 in range(0, padded_seq, BLOCK):
        j = j0 + tl.arange(0, BLOCK)
        mask = j < padded_seq

        orig = j - pad_left
        valid = mask & (orig >= 0) & (orig < seq_len)

        # x1 shape (batch, 1, seq_len); index [batch, 0, orig]
        v1 = tl.load(x1 + batch * seq_len + orig, mask=valid, other=0.0)
        v2 = tl.load(x2 + batch * seq_len + orig, mask=valid, other=0.0)

        # Along the reduced (padded inner) dim each vector has a single
        # non-zero element, so cosine similarity is exactly sign(v1 * v2),
        # and 0.0 where either vector is all-zero (padded columns).
        prod = v1 * v2
        sim = tl.where(prod > 0, 1.0, tl.where(prod < 0, -1.0, 0.0))
        tl.store(out + batch * out_len + j, sim, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, batch_size, sequence_length):
        super().__init__()
        # F.pad on last two dims format: (left, right, top, bottom)
        self.pad_left = padding_size[0]
        self.pad_right = padding_size[1]
        self.batch_size = batch_size
        self.sequence_length = sequence_length

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        batch = x1.shape[0]
        seq_len = x1.shape[-1]
        out_len = seq_len + self.pad_left + self.pad_right
        out = torch.empty(batch, out_len, dtype=torch.float32, device=x1.device)
        _pad_cosine_kernel[(batch,)](
            x1, x2, out,
            seq_len,
            self.pad_left,
            self.pad_right,
            out_len,
            BLOCK=128,
        )
        return out
