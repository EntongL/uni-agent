import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_kernel(
    x1, x2, out,
    n_rows, cols,
    left_pad, right_pad,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    acc_dot = 0.0
    acc_x = 0.0
    acc_y = 0.0
    for start in range(0, cols, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < cols
        col = left_pad + idx
        a = tl.load(x1 + row * cols + col, mask=mask, other=0.0)
        b = tl.load(x2 + row * cols + col, mask=mask, other=0.0)
        acc_dot += tl.sum(a * b)
        acc_x += tl.sum(a * a)
        acc_y += tl.sum(b * b)
    denom = tl.sqrt(acc_x) * tl.sqrt(acc_y)
    val = acc_dot / (denom + 1e-8)
    tl.store(out + row, val)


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
        # After F.pad with (left,right,top,bottom) on a (B,1,S) tensor:
        #   rows = B*1 + top + bottom, cols = S + left + right
        # Padded regions are zero, so dot/sum over padded cols is unaffected.
        # Compute cosine similarity over dim=1 (the feature/channel dim).
        b, c, s = x1.shape
        rows = b * c + top + bottom
        cols = s + left + right
        out = torch.empty(rows, device=x1.device, dtype=x1.dtype)
        BLOCK = 128
        grid = (rows,)
        _cosine_similarity_kernel[grid](
            x1, x2, out,
            rows, cols,
            left, right,
            BLOCK=BLOCK,
        )
        return out
