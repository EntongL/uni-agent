import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cosine_kernel(
    x1_ptr,
    x2_ptr,
    sim_ptr,
    rows,
    seq_len,
    top_pad,
    bottom_pad,
    left_pad,
    right_pad,
    BLOCK: tl.constexpr,
):
    # Each program computes the cosine similarity for one batch row.
    # F.pad(x, (left, right, top, bottom)) is applied to a (B, 1, L) tensor:
    #   - top/bottom pad the size-1 middle dimension with zeros
    #   - left/right pad the last (sequence) dimension with zeros
    # Only the left/right padding changes the values along the cosine dim;
    # the top/bottom zero rows carry no data and are dropped by dim=1 reduce.
    row = tl.program_id(0)
    vec_dim = seq_len + left_pad + right_pad
    cols = tl.arange(0, BLOCK)
    in_mask = cols < vec_dim
    # Data occupies [left_pad, left_pad + seq_len); everything else is 0.
    data_mask = in_mask & (cols >= left_pad) & (cols < left_pad + seq_len)
    data_cols = cols - left_pad
    x1 = tl.load(x1_ptr + row * seq_len + data_cols, mask=data_mask, other=0.0).to(tl.float32)
    x2 = tl.load(x2_ptr + row * seq_len + data_cols, mask=data_mask, other=0.0).to(tl.float32)
    dot = tl.sum(x1 * x2, axis=0)
    norm1 = tl.sqrt(tl.sum(x1 * x1, axis=0))
    norm2 = tl.sqrt(tl.sum(x2 * x2, axis=0))
    denom = norm1 * norm2
    denom = tl.where(denom == 0.0, 1.0, denom)
    sim = dot / denom
    tl.store(sim_ptr + row, sim)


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
        rows = x1.shape[0]
        seq_len = self.sequence_length
        vec_dim = seq_len + left + right
        out = torch.empty(rows, 1, device=x1.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(vec_dim)
        _pad_cosine_kernel[(rows,)](
            x1, x2, out, rows, seq_len,
            top, bottom, left, right,
            BLOCK=BLOCK,
        )
        return out
