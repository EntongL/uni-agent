import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cosine_kernel(
    x1, x2, out,
    seq_len, pad_left, pad_right,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    # Padded length
    padded_len = seq_len + pad_left + pad_right

    dot = tl.zeros((), dtype=tl.float32)
    n1 = tl.zeros((), dtype=tl.float32)
    n2 = tl.zeros((), dtype=tl.float32)

    for start in range(0, padded_len, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < padded_len

        # Map padded index back to original index; out-of-range -> 0
        orig = offs - pad_left
        x1_mask = mask & (orig >= 0) & (orig < seq_len)
        x2_mask = mask & (orig >= 0) & (orig < seq_len)

        v1 = tl.load(x1 + batch * seq_len + orig, mask=x1_mask, other=0.0)
        v2 = tl.load(x2 + batch * seq_len + orig, mask=x2_mask, other=0.0)

        dot += tl.sum(v1 * v2)
        n1 += tl.sum(v1 * v1)
        n2 += tl.sum(v2 * v2)

    denom = tl.sqrt(n1) * tl.sqrt(n2)
    sim = dot / denom
    tl.store(out + batch, sim)


class ModelNew(nn.Module):
    def __init__(self, padding_size, batch_size, sequence_length):
        super().__init__()
        # F.pad 2D format: (left, right, top, bottom)
        self.pad_left = padding_size[0]
        self.pad_right = padding_size[1]
        self.batch_size = batch_size
        self.sequence_length = sequence_length

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x1.shape[0], dtype=torch.float32, device=x1.device)
        _pad_cosine_kernel[(x1.shape[0],)](
            x1, x2, out,
            self.sequence_length,
            self.pad_left,
            self.pad_right,
            BLOCK=128,
        )
        return out
