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
    CHANNELS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Reference: F.pad(x, (left, right, top, bottom)) on a (B, 1, L) tensor.
    # PyTorch applies the pad tuple to the last two dims: dim2 (sequence) is
    # padded by (left, right) -> L+left+right, and dim1 (channel) by
    # (top, bottom) -> 1+top+bottom. The data lands at channel index top_pad
    # and sequence columns [left_pad, left_pad+seq_len). All other entries are
    # 0. F.cosine_similarity(..., dim=1) reduces over the channel dim, giving
    # (B, L+left+right).
    #
    # For each (batch, col) we build the padded channel vector for x1 and x2
    # (only the data channel is nonzero) and compute the cosine, matching
    # PyTorch's  dot / (norm1 * norm2 + eps)  formulation.
    b = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    out_mask = cols < (seq_len + left_pad + right_pad)
    data_mask = out_mask & (cols >= left_pad) & (cols < left_pad + seq_len)
    data_col = cols - left_pad
    x1 = tl.load(x1_ptr + b * seq_len + data_col, mask=data_mask, other=0.0).to(tl.float32)
    x2 = tl.load(x2_ptr + b * seq_len + data_col, mask=data_mask, other=0.0).to(tl.float32)
    # Channel vector has CHANNELS entries; only channel top_pad holds the data.
    chans = tl.arange(0, CHANNELS)
    is_data_chan = (chans == top_pad)
    v1 = tl.where(is_data_chan, x1, 0.0)  # (BLOCK,) broadcast across channels
    v2 = tl.where(is_data_chan, x2, 0.0)
    # dot / norms over the channel dim (only one nonzero channel contributes).
    dot = tl.sum(v1 * v2, axis=0)
    norm1 = tl.sqrt(tl.sum(v1 * v1, axis=0))
    norm2 = tl.sqrt(tl.sum(v2 * v2, axis=0))
    eps = 1e-8
    sim = dot / (norm1 * norm2 + eps)
    tl.store(sim_ptr + b * (seq_len + left_pad + right_pad) + cols, sim, mask=out_mask)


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
        channels = 1 + top + bottom
        out = torch.empty(batch, out_cols, device=x1.device, dtype=torch.float32)
        CHANNELS = triton.next_power_of_2(channels)
        BLOCK = triton.next_power_of_2(out_cols)
        _pad_cosine_kernel[(batch,)](
            x1, x2, out, batch, seq_len,
            top, bottom, left, right,
            CHANNELS=CHANNELS, BLOCK=BLOCK,
        )
        return out
