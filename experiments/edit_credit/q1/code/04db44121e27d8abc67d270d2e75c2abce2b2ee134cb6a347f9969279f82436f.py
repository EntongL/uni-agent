import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator (from reference):
#   x1 = F.pad(x1, (1, 2, 1, 2))   # 3D input (B, 1, S) -> (B, 3, S+3), zero fill
#   x2 = F.pad(x2, (1, 2, 1, 2))
#   out = F.cosine_similarity(x1, x2, dim=1)   # shape (B, S+3)
#
# Padding zeros out the entire rows j=0 and j=2 of dim=1, and the first/last
# three columns of dim=2.  cosine_similarity over dim=1 therefore yields:
#   - 0 for every j in {0, 2} (one of the two vectors is all-zero -> norm 0)
#   - 0 for the first and last three columns (those columns are all-zero)
#   - dot(x1, x2) / (||x1|| * ||x2||)  for the interior j==1, col in [3, S)
# We compute only the interior and emit zeros elsewhere.


@triton.jit
def _cosine_kernel(
    x1, x2, out,
    B, S, OUT_C,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    # interior row of dim=1 is index 1; interior columns are [3, S)
    base = b * S
    acc_dot = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc_n1 = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc_n2 = tl.zeros([BLOCK_C], dtype=tl.float32)
    for c0 in range(0, S, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        mask = c < S
        v1 = tl.load(x1 + base + c, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(x2 + base + c, mask=mask, other=0.0).to(tl.float32)
        acc_dot += v1 * v2
        acc_n1 += v1 * v1
        acc_n2 += v2 * v2
    denom = tl.sqrt(acc_n1) * tl.sqrt(acc_n2)
    denom = tl.where(denom == 0.0, 1.0, denom)
    val = acc_dot / denom

    # scatter into output row b, columns [3, 3+S)
    out_row = out + b * OUT_C + 3
    for c0 in range(0, S, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        mask = c < S
        tl.store(out_row + c, val, mask=mask)


@triton.jit
def _zero_fill_kernel(
    out, B, OUT_C,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    row = out + b * OUT_C
    for c0 in range(0, OUT_C, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        mask = c < OUT_C
        tl.store(row + c, tl.zeros([BLOCK_C], dtype=out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, batch_size, sequence_length):
        super().__init__()
        self.pad = padding_size
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        # pad = (left, right, top, bottom) applied to the last two dims
        left, right, top, bottom = padding_size
        self.out_rows = 1 + top + bottom          # dim=1 size after pad
        self.out_cols = sequence_length + left + right  # dim=2 size after pad
        self.left = left
        self.bottom = bottom

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        B = x1.shape[0]
        S = self.sequence_length
        out = torch.zeros((B, self.out_cols), dtype=torch.float32, device=x1.device)

        BLOCK_C = 128
        grid = (B,)
        _zero_fill_kernel[grid](out, B, self.out_cols, BLOCK_C=BLOCK_C, num_warps=4)
        _cosine_kernel[grid](x1, x2, out, B, S, self.out_cols, BLOCK_C=BLOCK_C, num_warps=4)
        return out
