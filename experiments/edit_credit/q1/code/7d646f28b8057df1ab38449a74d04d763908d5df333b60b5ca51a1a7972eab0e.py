import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cosine_kernel(
    x1_ptr,
    x2_ptr,
    sim_ptr,
    batch,
    seq_len,
    top_pad,
    bottom_pad,
    left_pad,
    right_pad,
    BLOCK: tl.constexpr,
):
    # Reference: F.pad(x, (left, right, top, bottom)) on a (B, 1, L) tensor.
    # PyTorch applies the pad tuple to the last 4 dims; with 3 dims present it
    # pads the last two dims: dim2 (sequence) by (left, right) and dim1
    # (channel) by (top, bottom). The padded tensor is (B, 1+top+bottom,
    # L+left+right). F.cosine_similarity(..., dim=1) then reduces over the
    # padded channel dim, producing (B, L+left+right).
    #
    # Only the original single channel carries data; the padded channel rows
    # are zero and contribute nothing to the dot/norm sums. So for each
    # (batch, col) output the cosine over the channel dim equals
    # x1[b,0,col] / (|x1[b,0,col]|) style per-column ratio:
    #   dot   = x1[b,0,c] * x2[b,0,c]
    #   norm1 = |x1[b,0,c]|, norm2 = |x2[b,0,c]|
    #   sim   = x1*x2 / (|x1|*|x2|)  (sign of the product, 0 where either is 0)
    b = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    out_cols = cols < seq_len
    # Data column index in the original (unpadded) sequence.
    in_mask = out_cols & (cols >= left_pad) & (cols < left_pad + seq_len)
    data_col = cols - left_pad
    x1 = tl.load(x1_ptr + b * seq_len + data_col, mask=in_mask, other=0.0).to(tl.float32)
    x2 = tl.load(x2_ptr + b * seq_len + data_col, mask=in_mask, other=0.0).to(tl.float32)
    dot = x1 * x2
    denom = tl.abs(x1) * tl.abs(x2)
    denom = tl.where(denom == 0.0, 1.0, denom)
    sim = dot / denom
    # Output layout is (B, L+left+right); padded columns are 0.
    tl.store(sim_ptr + b * (seq_len + left_pad + right_pad) + cols, sim, mask=out_cols)


class ModelNew(nn.Module):
    def __init__(self, padding_size, batch_size, sequence_length):
        super().__init__()
        self.pad = padding_size
        self.batch_size = batch_size
        self.sequence_length = sequence_length

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        left, right, top, bottom = self.pad
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        batch = x1.shape[0]
        seq_len = self.sequence_length
        out_cols = seq_len + left + right
        out = torch.empty(batch, out_cols, device=x1.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(out_cols)
        _pad_cosine_kernel[(batch,)](
            x1, x2, out, batch, seq_len,
            top, bottom, left, right,
            BLOCK=BLOCK,
        )
        return out
